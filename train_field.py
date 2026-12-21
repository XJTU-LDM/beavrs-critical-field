"""Train the rank-64 POD field network with critical-state supervision.

The input consists of four groups described in TRAINING.md.
Only fixed-boron fitting rows enter the POD. The critical anchors reuse fitting
configurations with an estimated input concentration and a critical target.
"""

import argparse
import csv
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy.linalg import svd
from torch import nn

RANK = 64
FIELD_SIZE = 193 * 24
SEED = 531
BATCH = 64
STEPS = 40_000
ROLES = ("fit", "anchor", "internal", "development")


class Rows(NamedTuple):
    x: np.ndarray
    b: np.ndarray
    field: np.ndarray


def load_rows(path):
    """Read numeric arrays and check partitioning by all nine bank positions."""
    rows, keys = {}, {}
    with np.load(path, allow_pickle=False) as archive:
        for role in ROLES:
            parts = []
            for name in Rows._fields:
                value = archive[f"{role}_{name}"]
                if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
                    raise ValueError(f"{role}_{name} must contain finite real numbers")
                parts.append(np.ascontiguousarray(value, dtype=np.float64))
            x, b, field = rows[role] = Rows(*parts)
            if b.ndim != 1 or b.size == 0 or x.shape != (b.size, 12):
                raise ValueError(f"{role} requires x[n,12] and b[n], n > 0")
            if field.shape != (b.size, FIELD_SIZE) or np.any(field < 0):
                raise ValueError(
                    f"{role}_field must have shape (n, {FIELD_SIZE}) and nonnegative shares"
                )
            if not np.allclose(field.sum(1), 1.0, rtol=0, atol=1e-10):
                raise ValueError(f"{role}_field rows must sum to one")
            flags = x[:, 9:]
            if not np.isin(flags, [0, 1]).all() or not (flags.sum(1) == 1).all():
                raise ValueError(f"{role} requires exactly one family flag per row")
            rods = x[:, :9]
            steps = (1.0 - rods) * 228
            if np.any((rods < 0) | (rods > 1)) or np.any(abs(steps - np.rint(steps)) > 1e-8):
                raise ValueError(
                    f"{role} requires integer withdrawal steps encoded as insertion fractions"
                )
            for j, (free, inserted) in enumerate([((2, 3), ()), ((1, 2), (3,)), ((0, 1), (2, 3))]):
                fixed = [k for k in range(9) if k not in free]
                expected = np.isin(fixed, inserted).astype(float)
                if not np.allclose(rods[flags[:, j] == 1][:, fixed], expected, rtol=0, atol=1e-12):
                    raise ValueError(f"{role} has inconsistent fixed banks for family {j}")
            keys[role] = set(map(tuple, np.rint(steps).astype(int)))
            if role in ("anchor", "development") and len(keys[role]) != b.size:
                raise ValueError(f"{role} expects one critical target per configuration")
    if not keys["anchor"] <= keys["fit"]:
        raise ValueError("Each critical anchor must be a fitting configuration")
    for a, b in (("fit", "internal"), ("fit", "development"), ("internal", "development")):
        if keys[a] & keys[b]:
            raise ValueError(f"Bank configurations overlap between {a} and {b}")
    if len(rows["fit"].b) <= RANK:
        raise ValueError("The centered training matrix requires at least 65 rows")
    return rows


def fit_pod(fields):
    """Equations (3) and (4), with one snapshot per row."""
    mean = fields.mean(0)
    centered = fields - mean
    _, singular, modes = svd(centered, full_matrices=False, lapack_driver="gesdd")
    rank = int((singular > max(singular[0] * 1e-10, 1e-14)).sum())
    if rank < RANK:
        raise ValueError("Numerical rank below 64")
    modes = modes[: min(rank, 256)]
    if np.max(np.abs(modes @ modes.T - np.eye(len(modes)))) >= 1e-10:
        raise ArithmeticError("POD orthogonality check failed")
    coefficients = centered @ modes.T
    scale = coefficients.std(0)
    scale = np.maximum(scale, max(1e-12, scale.max() * 1e-8))
    return dict(
        mean=mean,
        basis=modes[:RANK].copy(),
        coefficient_mean=coefficients.mean(0)[:RANK],
        coefficient_scale=scale[:RANK],
    )


class FieldModel(nn.Module):
    """The final 43,072-parameter coefficient model and fixed POD decoder."""

    def __init__(self, pod):
        super().__init__()
        for key, value in pod.items():
            self.register_buffer(key, torch.as_tensor(value, dtype=torch.float64))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED + 1_000_000)
            # Match the CPU initialization followed by conversion to FP64.
            self.coefficients = nn.Sequential(
                nn.Linear(13, 128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, RANK),
            ).double()

    def forward(self, x, b):
        midpoints = b.new_tensor([902.0, 810.0, 750.0])
        scaled_b = (b - midpoints[x[:, 9:].argmax(1)]) / 100
        z = self.coefficients(torch.cat((x, scaled_b[:, None]), 1))
        c = self.coefficient_mean + z * self.coefficient_scale
        raw = self.mean + c @ self.basis
        positive = raw.clamp_min(0)
        total = positive.sum(1, keepdim=True)
        valid = torch.isfinite(raw).all(1, keepdim=True) & torch.isfinite(total) & (total > 1e-14)
        return positive / torch.where(valid, total, torch.full_like(total, float("nan")))


def scaled_loss(predicted, target):
    """Equation (8) averaged over the rows of the given batch."""
    return ((predicted - target).square().sum(1) / (target.square().sum(1) * 0.05**2)).mean()


@torch.no_grad()
def selection_loss(model, group):
    x, b, field = group
    diff = model(x, b) - field
    error = (diff.square().sum(1) / field.square().sum(1)).sqrt()
    return (error / 0.05).square().mean(), error.mean() * 100


def save_weights(model, out):
    """Save numeric arrays under the keys expected by the inference script."""
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    temp = out / "field.tmp.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(out / "field.npz")


def train(rows, out, device):
    """Fit only the field branch. Upstream estimates are supplied as inputs."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = FieldModel(fit_pod(rows["fit"].field)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-6)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=0.0001)
    generator = torch.Generator(device=device).manual_seed(SEED + 2_000_000)
    torch.manual_seed(SEED)
    batches = {k: tuple(torch.as_tensor(a, device=device) for a in group) for k, group in rows.items()}
    x, b, f = batches["fit"]
    ax, ab, af = batches["anchor"]
    best, best_step = float("inf"), 0
    with (out / "history.csv").open("x", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(
            ["step", "objective", "score", "dev_error_pct", "internal_error_pct", "selected_step"]
        )
        for step in range(1, STEPS + 1):
            model.train()
            ids = torch.randperm(len(x), device=device, generator=generator)[:BATCH]
            optimizer.zero_grad(set_to_none=True)
            loss = 10 * scaled_loss(model(x[ids], b[ids]), f[ids])
            if step > 1_000:
                loss = loss + scaled_loss(model(ax, ab), af)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step != 1 and step % 250:
                continue
            model.eval()
            dev, dev_error = selection_loss(model, batches["development"])
            internal, internal_error = selection_loss(model, batches["internal"])
            score = float(dev + 0.25 * internal)
            if not np.isfinite(score):
                raise FloatingPointError(f"Nonfinite selection criterion at step {step}")
            if score < best:
                best, best_step = score, step
                save_weights(model, out)
            writer.writerow(
                [step, loss.item(), score, dev_error.item(), internal_error.item(), best_step]
            )
            log.flush()
            if step - best_step >= 8_000:
                break
    print(f"Selected step {best_step} with score {best:.8g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="NPZ with the arrays specified in TRAINING.md")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check-only", action="store_true", help="Validate array and split structure and exit"
    )
    mode.add_argument(
        "--output", type=Path, help="New directory for the selected weights and training history"
    )
    args = parser.parse_args()
    rows = load_rows(args.archive)
    if args.check_only:
        for role, data in rows.items():
            print(f"{role}: {len(data.b)} fields")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    train(rows, args.output, args.device)


if __name__ == "__main__":
    main()
