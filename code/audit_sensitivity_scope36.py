"""Check the covariance-perturbation example exactly, using archived fixed fits."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from check_estimator_geometry35 import add, check, det2, mass, matrix, maxentry, operator, scale


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sensitivity_scope36.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def residual(a, c, d):
    return add(operator(a, c, d), add(c, scale(-1, a)))


def audit():
    old_report = ROOT / "results/estimator_geometry35.json"
    old_checker = ROOT / "code/check_estimator_geometry35.py"
    old_sha = digest(old_report)
    check(old_sha == "39ca302215f4390ae5f6dbe5e4615b5f11d98111af33c15c2a041244a768ea1e",
          "The archived example report differs from Revision35")
    prior = json.loads(old_report.read_text(encoding="utf-8"))
    check(digest(old_checker) == prior["checker_sha256"], "The arithmetic helper changed")
    ex = prior["exact_example"]
    a = matrix(ex["input"]["A"])
    c = matrix(ex["input"]["C"])
    lam = Fraction(ex["input"]["lambda"])
    fits = {k: matrix(ex[k]["solution"]) for k in ("Dantzig", "D_trace")}
    radius = Fraction(1, 8)
    measure = {}
    corners = []
    for name, d in fits.items():
        check(maxentry(residual(a, c, d)) == lam, "Exact nominal fit must meet tolerance")
        measure[name] = {
            "fixed_fit": d,
            "entrywise_mass": mass(d),
            "nominal_residual_maxentry": lam,
            "common_envelope": lam + radius + radius * maxentry(a) * mass(d),
        }
    for u, v, w in product((-radius, radius), repeat=3):
        f = matrix(((u, v), (v, w)))
        cp = add(c, f)
        minors = (cp[0][0], det2(cp))
        check(all(m > 0 for m in minors), "Every perturbed covariance vertex must be SPD")
        row = {"F": f, "C_plus_F_leading_principal_minors": minors}
        for name, d in fits.items():
            r = residual(a, cp, d)
            r11 = lam + (u - v/8 if name == "Dantzig" else 7*u/8)
            check(r11 == r[0][0], "First residual entry differs from closed form")
            row[name] = {"residual": r, "maxentry": maxentry(r)}
        corners.append(row)
    for name, m in measure.items():
        worst = max(row[name]["maxentry"] for row in corners)
        m["exact_worst_residual"] = worst
        m["attaining_vertex_indices_zero_based"] = [
            i for i, row in enumerate(corners) if row[name]["maxentry"] == worst
        ]
        check(worst <= m["common_envelope"], "Envelope must bound every vertex")
    ds, dt = measure["Dantzig"], measure["D_trace"]
    check((ds["common_envelope"], dt["common_envelope"]) ==
          (Fraction(317, 192), Fraction(213, 128)), "Exact envelope values disagree")
    check((ds["exact_worst_residual"], dt["exact_worst_residual"]) ==
          (Fraction(105, 64), Fraction(103, 64)), "Exact suprema disagree")
    check(ds["common_envelope"] < dt["common_envelope"] and
          ds["exact_worst_residual"] > dt["exact_worst_residual"], "Reversal not established")
    return {
        "schema": "sensitivity-scope-36-v1", "passed": True, "arithmetic": "fractions.Fraction",
        "frozen_example_report_sha256": old_sha, "frozen_example_checker_sha256": digest(old_checker),
        "checker_sha256": digest(Path(__file__)),
        "example": {"A": a, "C": c, "lambda": lam, "e": 0, "f": radius},
        "support": "F is symmetric with three independent entries in [-1/8,1/8]. E is zero.",
        "positive_definiteness": "All eight vertex matrices C+F have positive leading principal minors. "
                                 "Every other C+F is their convex combination and hence positive definite.",
        "vertex_argument": "With A and D fixed the residual matrix is affine in F. Its entrywise maximum "
                           "absolute value is convex. The value at any convex combination of the eight "
                           "vertices is bounded by the largest vertex value. Since all vertices are admissible, "
                           "their largest value is the exact maximum over the prescribed covariance set.",
        "fits": measure, "vertices": corners,
        "interpretation": "This is a deterministic calculation on the original two-dimensional example. "
                          "The smaller common envelope can accompany a larger exact worst-case residual. "
                          "No fitted data, performance metric, or PPA trajectory enters the calculation.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write the checked result. Default verifies it read-only.")
    args = parser.parse_args()
    data = (json.dumps(audit(), indent=2, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    if args.write:
        OUT.write_bytes(data)
    else:
        check(OUT.read_bytes() == data, "Stored report differs from the exact recomputation")
    print("Eight vertices, two envelopes and two exact suprema verified. Report SHA-256:", sha256(data).hexdigest())
