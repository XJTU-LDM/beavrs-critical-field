"""Check selected paper summaries from the accompanying CSV extracts.

The extracts cover selected results in Figs. 3–5 and 7, Tables 4–6 and
their supporting paired error records. The labels identify configurations.
This script does arithmetic on archived errors, without training models,
estimating new error fields, or performing a transport calculation.

The development set was used in model selection. The six follow-up cases
combine four candidates and two previously examined diagnostics. Differences
are in percentage points (pp). A positive difference favors L1 or H.
"""

import csv
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent
SEEDS = range(531, 536)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(name, *keys):
    """Index records by unique keys so CSV row order has no meaning."""
    indexed = {}
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row.pop(k) for k in keys)
            require(key not in indexed, f"Duplicate {key} in {name}")
            numbers = {k: float(v) for k, v in row.items()}
            require(all(map(isfinite, numbers.values())), f"Nonfinite entry at {key}")
            indexed[key] = numbers
    return indexed


def report(label, value, printed, unit="pp"):
    """Compare the computed number with the manuscript at its printed precision."""
    precision = len(printed.partition(".")[2])
    result = f"{value:.{precision}f}"
    require(result == printed, f"{label}: got {result}, expected {printed}")
    print(f"  {label}: {result} {unit}".rstrip())


def training_comparisons():
    print("Development | representation and critical-state supervision")
    rows = load("fitting_comparisons.csv", "arm", "seed")
    arms = ("old32", "new32", "new64", "new128", "L0", "L1")
    keys = {(a, str(s)) for a in arms for s in (SEEDS if a in ("L0", "L1") else (531, 532))}
    require(rows.keys() == keys, "Check arm and seed coverage")
    require(all(v["n_cases"] == 19 for v in rows.values()), "Unexpected denominator")
    errors = {k: v["mean_field_error_pct"] for k, v in rows.items()}
    means = {a: mean(v for (arm, _), v in errors.items() if arm == a) for a in arms}
    # old32 and new32 use a subset and all fitting snapshots, respectively.
    for arm, ref in zip(arms, ("2.6022", "1.9459", "1.6764", "1.6734", "1.7459", "1.6901")):
        report(arm, means[arm], ref, "%")
    report("Rank-32 reduction", means["old32"] - means["new32"], "0.6563")
    report("Rank-32 relative reduction", 100 * (1 - means["new32"] / means["old32"]), "25.22", "%")
    report("Rank 64 minus rank 128", means["new64"] - means["new128"], "0.0030")
    # L0 and L1 share the scalar estimate within a seed. L1 adds the critical fields.
    differences = {s: errors["L0", str(s)] - errors["L1", str(s)] for s in SEEDS}
    report("L0 minus L1, mean of five paired runs", mean(differences.values()), "0.0558")
    report("Seeds favoring L1", sum(x > 0 for x in differences.values()), "5", "of 5")
    return differences


def development(differences):
    rows = load("development.csv", "case")
    expected = {"AB": [1, 3, 6, 7, 8], "BC": range(1, 9), "CD": [1, 2, 4, 5, 6, 7]}
    keys = {(f"{bank}-{i:02d}",) for bank, ids in expected.items() for i in ids}
    require(rows.keys() == keys, "Check development case coverage")

    def average(column):
        return mean(row[column] for row in rows.values())

    columns = [f"L0_minus_L1_{s}_pp" for s in SEEDS]
    for s, col in zip(SEEDS, columns):
        require(isclose(average(col), differences[s], abs_tol=1e-11, rel_tol=0),
                f"Inconsistent supervision contrast for seed {s}")
    wins = sum(mean(row[c] for c in columns) > 0 for row in rows.values())
    report("Configurations favoring L1 after averaging over seeds", wins, "14", "of 19")

    print("Development | corrected POD-GP (G) minus neural field predictor (H)")
    # These terms are contributions to the full-field difference in Eq. (S5).
    terms = ("assembly_mean_pp", "common_axial_pp", "local_axial_pp")
    for (case,), row in rows.items():
        require(isclose(fsum(row[k] for k in terms), row["G_minus_H_pp"], abs_tol=1e-11, rel_tol=0),
                f"Spatial decomposition mismatch for {case}")
    report("Full field", average("G_minus_H_pp"), "0.3660")
    report("Assembly means", average(terms[0]), "0.0037")
    report("Common axial profile", average(terms[1]), "0.1941")
    report("Assembly-specific axial variation", average(terms[2]), "0.1682")
    report("Combined axial contribution", average(terms[1]) + average(terms[2]), "0.3623")
    report("Cases favoring H", sum(r["G_minus_H_pp"] > 0 for r in rows.values()), "15", "of 19")


def follow_up_training(cases):
    """Within each seed, L0 and L1 take the paired neural estimate of boron."""
    rows = load("follow_up_supervision.csv", "case", "seed")
    keys = {(case, str(seed)) for case in cases for seed in SEEDS}
    require(rows.keys() == keys, "Check matched follow-up case and seed coverage")
    l0 = mean(r["L0_pct"] for r in rows.values())
    l1 = mean(r["L1_pct"] for r in rows.values())
    report("L0, mean full-field error", l0, "1.9249", "%")
    report("L1, mean full-field error", l1, "1.8545", "%")
    report("L0 minus L1", l0 - l1, "0.0704")
    delta = {key: r["L0_pct"] - r["L1_pct"] for key, r in rows.items()}
    case_means = [mean(delta[c, str(s)] for s in SEEDS) for c in cases]
    seed_means = [mean(delta[c, str(s)] for c in cases) for s in SEEDS]
    report("Cases favoring L1 after averaging over seeds", sum(x > 0 for x in case_means), "6", "of 6")
    report("Seeds favoring L1 after averaging over cases", sum(x > 0 for x in seed_means), "4", "of 5")
    report("Pairs favoring L1", sum(x > 0 for x in delta.values()), "21", "of 30")


def profiles(rows):
    """Both predictors use the same scalar GP estimate of boron."""
    for key, g_ref, h_ref, wins in (
        ("axial", "1.2843", "0.7150", "3"),
        ("radial", "1.4438", "1.2067", "5"),
    ):
        g = [r[f"G_{key}_pct"] for r in rows.values()]
        h = [r[f"H_{key}_pct"] for r in rows.values()]
        report(f"G, mean {key} error", mean(g), g_ref, "%")
        report(f"H, mean {key} error", mean(h), h_ref, "%")
        report(f"Cases favoring H ({key})", sum(a > b for a, b in zip(g, h)), wins, "of 6")
    for predictor in ("G", "H"):
        flags = [r[f"{predictor}_assembly_match"] for r in rows.values()]
        require(set(flags) <= {0, 1}, "Expected binary assembly match indicators")
        report(f"{predictor}, highest-share assembly matches", sum(flags), "0", "of 6")


def follow_up():
    print("Follow-up | four candidates and two diagnostic cases")
    rows = load("follow_up.csv", "case", "role")
    keys = {(bank, "candidate") for bank in ("AB-002", "BC-001", "BC-002", "CD-001")}
    keys.update({("AB-001", "diagnostic"), ("CD-002", "diagnostic")})
    require(rows.keys() == keys, "Check follow-up cases and roles")
    follow_up_training({case for case, role in rows})
    print("Follow-up | G minus H at the same estimated critical boron")
    profiles(rows)
    # Combined errors use the reference built from the two sets of raw scores.
    # The source-specific differences are separate sensitivity calculations.
    g = mean(r["G_pct"] for r in rows.values())
    h = mean(r["H_pct"] for r in rows.values())
    report("G, mean full-field error", g, "2.5159", "%")
    report("H, mean full-field error", h, "1.8456", "%")
    report("G minus H", g - h, "0.6703")
    report("Relative reduction", 100 * (g - h) / g, "26.64", "%")
    reversals = []
    paired_wins = 0
    for (case, role), row in sorted(rows.items()):
        delta = row["G_pct"] - row["H_pct"]
        warm, uniform = row["G_minus_H_warm_pp"], row["G_minus_H_uniform_pp"]
        print(f"  {case} ({role}) | combined {delta:+.4f}, warm {warm:+.4f}, uniform {uniform:+.4f} pp")
        paired_wins += min(delta, warm, uniform) > 0
        if warm * uniform < 0:
            reversals.append(case)
    report("Combined references favoring H", sum(r["G_pct"] > r["H_pct"] for r in rows.values()), "5", "of 6")
    report("Cases favoring H with both sources and the combined reference", paired_wins, "5", "of 6")
    require(reversals == ["CD-002"], f"Unexpected source sensitivity: {reversals}")
    print("  Ranking reversal between initial sources:", ", ".join(reversals))


if __name__ == "__main__":
    development(training_comparisons())
    follow_up()
