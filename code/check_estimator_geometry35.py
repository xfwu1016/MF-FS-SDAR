"""Verify the two-estimator example exactly and record the covariance perturbation proof."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


def matrix(rows):
    return tuple(tuple(Fraction(x) for x in row) for row in rows)


def add(a, b):
    return matrix([[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)])


def scale(scalar, a):
    return matrix([[scalar * x for x in row] for row in a])


def multiply(a, b):
    return matrix([[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a])


def operator(a, c, x):
    return scale(Fraction(1, 2), add(multiply(multiply(a, x), c), multiply(multiply(c, x), a)))


def det2(x):
    return x[0][0] * x[1][1] - x[0][1] * x[1][0]


def maxentry(x):
    return max(abs(v) for row in x for v in row)


def mass(x):
    return sum(abs(v) for row in x for v in row)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_hash(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(data).hexdigest()


def exact_example():
    inputs = {"A": [[2, 3], [3, 5]], "C": [[4, 4], [4, 5]], "lambda": "3/2"}
    a, c = matrix(inputs["A"]), matrix(inputs["C"])
    b = add(a, scale(-1, c))
    lam = Fraction(inputs["lambda"])
    for x in (a, c):
        check(x[0][1] == x[1][0] and x[0][0] > 0 and det2(x) > 0, "Covariance is not SPD")
    e11, e22 = matrix([[1, 0], [0, 0]]), matrix([[0, 0], [0, 1]])
    le11, le22 = operator(a, c, e11), operator(a, c, e22)
    check(le11 == matrix([[8, 10], [10, 12]]), "First basis image")
    check(le22 == matrix([[12, "35/2"], ["35/2", 25]]), "Second basis image")
    dt, ds = scale(Fraction(-1, 16), e11), scale(Fraction(-1, 24), e22)
    rdt, rds = (add(operator(a, c, x), scale(-1, b)) for x in (dt, ds))
    check(rdt == matrix([["3/2", "3/8"], ["3/8", "-3/4"]]), "D-trace residual")
    check(rds == matrix([["3/2", "13/48"], ["13/48", "-25/24"]]), "Dantzig residual")

    # D-trace stationarity requires G=-R/lambda in the entrywise l1 subgradient.
    g = scale(-1 / lam, rdt)
    for row, grow in zip(dt, g):
        for v, gv in zip(row, grow):
            check(gv == (1 if v > 0 else -1) if v else abs(gv) <= 1, "D-trace KKT")

    # On the full 2 x 2 space, L(D)_11 = <E11,L(D)> = <L(E11),D>.
    # Its attainable interval under Dantzig feasibility is [B11-lambda,B11+lambda].
    interval = [b[0][0] - lam, b[0][0] + lam]
    required_moment = max(interval[0], -interval[1], Fraction(0))
    lower_bound = required_moment / maxentry(le11)
    maxima = [(i, j) for i in range(2) for j in range(2) if abs(le11[i][j]) == maxentry(le11)]
    check(maxentry(rds) <= lam and mass(ds) == lower_bound, "Dantzig feasibility or lower bound")
    check(maxima == [(1, 1)] and required_moment > 0 and interval[1] < 0,
          "Equality in the l1 lower bound must force support (2,2) and negative first moment")
    check(le22[0][0] * ds[1][1] == interval[1], "Dantzig unique active coefficient")
    check(mass(ds) < mass(dt), "Strict ordering")

    # If DS were a D-trace optimum at rho>=0, its negative active (2,2)
    # coefficient would require R_DS,22=rho. This value is strictly negative.
    check(ds[1][1] < 0 and rds[1][1] < 0, "Nonnegative penalty path exclusion")
    return {
        "input": inputs, "input_canonical_json_sha256": canonical_hash(inputs),
        "B": b, "positive_definiteness": {
            "A_leading_principal_minors": [a[0][0], det2(a)],
            "C_leading_principal_minors": [c[0][0], det2(c)]},
        "L_E11": le11, "L_E22": le22,
        "D_trace": {"solution": dt, "residual": rdt, "subgradient": g, "entrywise_l1": mass(dt),
                    "stationarity": "R+lambda*G=0, with G in the entrywise l1 subgradient.",
                    "uniqueness": "A,C are SPD. For H nonzero, <H,L(H)> is half the sum of "
                                  "the squared Frobenius norms of A^(1/2) H C^(1/2) and "
                                  "C^(1/2) H A^(1/2), hence strictly positive."},
        "Dantzig": {"solution": ds, "residual": rds, "entrywise_l1": mass(ds),
                    "residual_maxentry": maxentry(rds), "feasible_L_D_11_interval": interval,
                    "minimum_absolute_L_D_11": required_moment,
                    "L_E11_maxentry": maxentry(le11), "entrywise_l1_lower_bound": lower_bound,
                    "uniqueness": "Feasibility forces |L(D)_11| >= 1/2. Self-adjointness gives "
                                  "|L(D)_11| = |<L(E11),D>| <= 12 |D|_1. The absolute weight "
                                  "12 occurs only at (2,2), so equality forces support there "
                                  "and L(D)_11=-1/2. This fixes D_22=-1/24."},
        "path_exclusion": {"active_coefficient_index_one_based": [2, 2],
                           "active_coefficient": ds[1][1], "required_D_trace_penalty": rds[1][1],
                           "conclusion": "At a negative active coefficient D-trace stationarity "
                                         "requires R_22=rho. Here R_22<0 excludes every rho>=0."},
        "interpretation": "Exact model-specific example of strict mass ordering and distinct paths. "
                          "It is not a benchmark of statistical recovery, computation, or classification."
    }


def perturbation_proof():
    # Each word represents a noncommutative product, so no symmetry of D or
    # commutation of the covariance factors is assumed in the expansion.
    terms = Counter(f"{left}D{right}" for left in "AE" for right in "CF")
    terms.update(f"{left}D{right}" for left in "CF" for right in "AE")
    terms.subtract(["ADC", "CDA"])
    expected = ["ADF", "CDE", "EDC", "EDF", "FDA", "FDE"]
    check(+terms == Counter(expected) and not -terms, "Ordered perturbation expansion")
    return {
        "statement": "Let R_A,C(D)=L_A,C(D)-(A-C), with L_A,C(D)=(ADC+CDA)/2. "
                     "Keep D fixed and suppose ||E||max<=e, ||F||max<=f.",
        "twice_operator_change_terms": expected,
        "residual_change": "R_(A+E,C+F)(D)-R_A,C(D) is one half of the six ordered "
                           "matrix products above, minus E plus F.",
        "entrywise_product_bound": "For each i,j, |(PDQ)_ij| <= sum_(k,l) "
                                   "|P_ik| |D_kl| |Q_lj| <= ||P||max |D|_1 ||Q||max.",
        "paired_term_bounds_before_halving": [
            "||EDC||max and ||CDE||max are each <= e ||C||max |D|_1.",
            "||ADF||max and ||FDA||max are each <= f ||A||max |D|_1.",
            "||EDF||max and ||FDE||max are each <= e f |D|_1."],
        "residual_bound": "If ||R_A,C(D)||max<=lambda, the perturbed residual norm is "
                          "<=lambda+e+f+(e||C||max+f||A||max+e*f)|D|_1.",
        "optimization_interpretation": "All other terms in this uniform upper bound are common to "
                                       "nominally feasible fits. A Dantzig optimum minimises its "
                                       "coefficient-dependent term. A matched, attained D-trace "
                                       "optimum is among the feasible competitors by its KKT condition.",
        "scope": "The displayed bound concerns a fixed nominally feasible fit. It is an upper bound, "
                 "not an ordering of realised residuals, fitted-solution changes, estimation error, "
                 "or classification risk. No distribution or measured perturbation radius is assumed."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]
                        / "results" / "estimator_geometry35.json")
    args = parser.parse_args()
    report = {"schema": "estimator-geometry-35-v1", "passed": True,
              "checker_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "arithmetic": "Python standard-library fractions.Fraction; rational outputs are strings.",
              "exact_example": exact_example(), "covariance_perturbation": perturbation_proof()}
    data = (json.dumps(report, default=str, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(json.dumps({"passed": True, "checker_sha256": report["checker_sha256"],
                      "input_canonical_json_sha256": report["exact_example"]["input_canonical_json_sha256"],
                      "report_sha256": sha256(data).hexdigest(), "report": str(args.output)}))


if __name__ == "__main__":
    main()
