"""Predict the critical boron concentration and fission shares for model H.

The two withdrawal positions follow the order in the family name. The
remaining banks are fixed by that family. Each field entry is a fraction
of core fissions in one assembly and axial interval. The checks here apply
to numerical surrogate outputs, independently of any transport verification.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from scipy.special import expit


MODEL_DIR = Path(__file__).resolve().parent
# Family identifier, CBC search bounds (ppm) and feature centering (ppm).
FAMILIES = ("CD", "BC", "AB")
BOUNDS = {"CD": (765, 1020), "BC": (650, 1000), "AB": (600, 900)}
MID = {"CD": 902.0, "BC": 810.0, "AB": 750.0}


def assembly_centers_cm():
    """Assembly centers in field order, with x increasing within each row."""
    widths = (7, 11, 13, 13, 15, 15, 15, 15, 15, 15, 15, 13, 13, 11, 7)
    return 21.50364 * np.array(
        [(x, y) for y, n in enumerate(widths, -7)
         for x in range(-(n // 2), n // 2 + 1)], dtype=np.float64
    )


def axial_edges_cm():
    """Bottom and top edges of the 24 scoring intervals in increasing z."""
    return np.linspace(35.0, 419.704, 25)


def _load(path, shapes):
    """Read the numeric arrays with fixed dimensions for the rank-64 model."""
    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        for key, shape in shapes.items():
            a = archive[key]
            if a.dtype != np.float64 or a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid array {key} in {path}")
            arrays[key] = a
    return arrays


def _gp_schema():
    shapes = {}
    for family, count in zip(FAMILIES, (813, 439, 450)):
        for key, shape in {
            "centers": (count, 3), "dual": (count,), "length": (3,),
            "amplitude": (), "x_mean": (3,), "x_sd": (3,),
            "y_mean": (), "y_scale": (),
        }.items():
            shapes[f"{family}_{key}"] = shape
    return shapes


def _field_schema():
    shapes = {
        "mean": (4632,), "basis": (64, 4632),
        "coefficient_mean": (64,), "coefficient_scale": (64,),
    }
    for layer, n_in, n_out in [(0, 13, 128), (2, 128, 128), (4, 128, 128), (6, 128, 64)]:
        shapes[f"coefficients.{layer}.weight"] = (n_out, n_in)
        shapes[f"coefficients.{layer}.bias"] = (n_out,)
    return shapes


def _bank_features(family, first, second):
    """Build A, B, C, D, SA through SE insertion fractions and family flags."""
    if family not in FAMILIES:
        raise ValueError("The bank pair must be CD, BC or AB")
    w = np.array([first, second], dtype=np.float64)
    if w.shape != (2,) or not (np.isfinite(w) & (w >= 0) & (w <= 228)).all():
        raise ValueError("Provide two finite withdrawal steps in [0, 228]")
    j = FAMILIES.index(family)
    x = np.zeros(12)
    x[4 - j:4] = 1.0  # fully inserted regulating banks after the free pair
    x[2 - j:4 - j] = 1.0 - w / 228.0
    x[9 + j] = 1.0
    return x


class PredictionError(ValueError):
    """The query did not produce a valid numerical prediction."""


def _root(rho, bounds):
    """Resolve exactly one candidate with negative local reactivity slope."""
    grid = np.linspace(*bounds, 65)
    values = rho(grid)
    if not np.isfinite(values).all():
        raise PredictionError("Nonfinite reactivity on the scan grid")
    near = np.abs(values) <= 1e-10
    # Count each contiguous near-zero block once, excluding adjacent crossings.
    roots = np.flatnonzero(near & ~np.r_[False, near[:-1]])
    crossings = np.flatnonzero(
        ((values[:-1] < 0) != (values[1:] < 0)) & ~near[:-1] & ~near[1:]
    )
    count = roots.size + crossings.size
    if count != 1:
        raise PredictionError(f"Expected one root candidate, found {count}")
    if roots.size:
        lo = hi = b = float(grid[roots[0]])
    else:
        i = crossings[0]
        lo, hi = grid[i : i + 2]
        b = brentq(lambda v: float(rho([v])[0]), lo, hi, xtol=1e-9)
    slope = float((rho([b + 0.001])[0] - rho([b - 0.001])[0]) / 0.002)
    if not np.isfinite(slope) or slope >= 0:
        raise PredictionError("Expected a finite, negative local slope")
    return b, (lo, hi), slope


@dataclass(frozen=True)
class Prediction:
    cbc_ppm: float
    shares: np.ndarray  # (193 assemblies, 24 axial intervals), sum = 1
    bracket_ppm: tuple
    slope_pcm_per_ppm: float
    beta10_pcm_per_ppm: float  # NaN if a +/-10 ppm endpoint is outside the domain


class Predictor:
    """Load the fitted scalar GP and the neural POD coefficient predictor once."""

    def __init__(self, field_path=MODEL_DIR / "field.npz", gp_path=MODEL_DIR / "gp.npz"):
        self.gp = _load(gp_path, _gp_schema())
        self.field = _load(field_path, _field_schema())
        for family in FAMILIES:
            for key in ("length", "x_sd", "y_scale", "amplitude"):
                if (self.gp[f"{family}_{key}"] <= 0).any():
                    raise ValueError(f"Nonpositive GP parameter {family} {key}")
        if (self.field["coefficient_scale"] <= 0).any():
            raise ValueError("Coefficient scales must be positive")

    def _reactivity(self, family, x):
        """Return the posterior mean function in pcm at fixed bank positions."""
        p = {k[3:]: v for k, v in self.gp.items() if k.startswith(family + "_")}
        j = FAMILIES.index(family)
        free = x[2 - j:4 - j]
        centers = p["centers"] / p["length"]

        def rho(boron_ppm):
            b = np.asarray(boron_ppm, dtype=np.float64)
            features = np.empty((b.size, 3))
            features[:, :2] = free
            features[:, 2] = (b - MID[family]) / 100.0
            standard = (features - p["x_mean"]) / p["x_sd"]
            # Anisotropic Matérn covariance with smoothness 5/2.
            d = np.sqrt(5.0) * cdist(standard / p["length"], centers)
            k = (1.0 + d + d**2 / 3.0) * np.exp(-d)
            return ((p["amplitude"] * k) @ p["dual"]) * p["y_scale"] + p["y_mean"]

        return rho

    def _field(self, family, x, b):
        p = self.field
        z = np.r_[x, (b - MID[family]) / 100.0]
        for layer in (0, 2, 4, 6):
            name = f"coefficients.{layer}."
            z = p[name + "weight"] @ z + p[name + "bias"]
            if layer != 6:
                z = z * expit(z)  # SiLU
        coefficients = p["coefficient_mean"] + z * p["coefficient_scale"]
        raw = p["mean"] + coefficients @ p["basis"]
        positive = np.maximum(raw, 0.0)
        total = positive.sum()
        if not np.isfinite(raw).all() or not np.isfinite(total) or total <= 1e-14:
            raise PredictionError("Invalid POD reconstruction")
        shares = positive / total
        if (shares < 0).any() or abs(shares.sum() - 1.0) > 1e-10:
            raise PredictionError("Invalid normalization")
        return shares.reshape(193, 24)

    def predict(self, family, first, second):
        """Run the two-stage prediction for one pair of withdrawal positions."""
        x = _bank_features(family, first, second)
        bounds = BOUNDS[family]
        rho = self._reactivity(family, x)
        b, bracket, slope = _root(rho, bounds)
        shares = self._field(family, x, b)
        beta10 = np.nan
        if b - 10 >= bounds[0] and b + 10 <= bounds[1]:
            beta10 = float((rho([b - 10])[0] - rho([b + 10])[0]) / 20)
        return Prediction(b, shares, bracket, slope, beta10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("first", type=float, help="Withdrawal steps of the first bank")
    parser.add_argument("second", type=float, help="Withdrawal steps of the second bank")
    parser.add_argument("--field", type=Path, default=MODEL_DIR / "field.npz",
                        help="Optional rank-64 field weights")
    parser.add_argument("--output", type=Path, help="Write a new numeric NPZ file")
    args = parser.parse_args()
    try:
        result = Predictor(field_path=args.field).predict(args.family, args.first, args.second)
        if args.output:
            with args.output.open("xb") as stream:
                np.savez_compressed(
                    stream, cbc_ppm=result.cbc_ppm, shares=result.shares,
                    assembly_xy_cm=assembly_centers_cm(), z_edges_cm=axial_edges_cm(),
                    bracket_ppm=result.bracket_ppm, slope_pcm_per_ppm=result.slope_pcm_per_ppm,
                    beta10_pcm_per_ppm=result.beta10_pcm_per_ppm,
                    withdrawal_steps=np.array([args.first, args.second]),
                    family_cd_bc_ab=np.eye(3)[FAMILIES.index(args.family)],
                )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"CBC: {result.cbc_ppm:.9f} ppm")
    print(f"Fission shares: {result.shares.shape}, sum: {result.shares.sum():.12f}")


if __name__ == "__main__":
    main()

