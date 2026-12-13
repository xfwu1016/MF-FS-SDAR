"""Compare stored PPA endpoints and feasibility witnesses on the same empirical inputs.

Run without arguments to verify the two published output files. Use --write to
regenerate those files. All constraint evaluations use Python integer arithmetic
on the exact binary64 values saved in the original checkpoints.
"""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

import audit_feasibility35 as prior


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
TABLE = DATA / "certificate_scope36_endpoints.csv"
SUMMARY = DATA / "certificate_scope36_summary.json"
FROZEN = {
    "code/audit_feasibility35.py": "c39d6f268c24d012d04919a5dd48382034739b493ec10d323f5bc5c194ad3db7",
    "results/classification_step_audit.csv": "d9f8862dafebfa89b48a0da81828c4866d8060ea25bae95f979ba2cddd61e011",
    "results/feasibility35_witnesses.csv": "28916d846a54b372c5cd271f4c689dccb7fab518f63dc2f1874ab8b077de2fc0",
    "results/feasibility35_witnesses.npz": "33b7845c0fe9215bfa4fa4861b6ba4fb76d2d807b626a4f9f2e03a3e82ea04cf",
    "results/feasibility35_summary.json": "93f2db5f1ac59db96c535f07317a324e61db9f3614a04039c7bbf551206bd363",
}


def norm_max(numerators, denominator):
    return Fraction(max(abs(v) for v in numerators.flat), denominator)


def operator_image(a, da, c, dc, x):
    xx, dx = prior.as_integer_array(x)
    l1 = Fraction(sum(abs(v) for v in xx.flat), dx)
    if c is None:
        return a @ xx, da * dx, l1
    return (a @ xx) @ c + (c @ xx) @ a, 2 * da * dc * dx, l1


def get_residual(image, di, b, db):
    d = max(di, db)  # Both denominators are powers of two.
    return norm_max(image * (d // di) - b * (d // db), d)


def certify_one(sid, problem, stored_witness, binding):
    A, b, C, lam = prior.check_input(sid, problem)
    for key, arr in [("A", A), ("b", b), ("S2", C), ("witness", stored_witness)]:
        prior.require(prior.array_hash(arr) == binding[key + "_sha256"], f"Input checksum: {sid} {key}")
    prior.require(binding["checkpoint_sha256"] == problem["checkpoint_sha256"], f"Checkpoint binding: {sid}")
    with np.load(ROOT / problem["checkpoint_path"], allow_pickle=False) as z:
        endpoint = z["x"]
        tol = Fraction(float(z["tolerance"]))
        met = bool(z["converged"])
    prior.require(endpoint.dtype == np.float64 and endpoint.shape == b.shape and np.isfinite(endpoint).all(),
                  f"Endpoint shape or type: {sid}")
    capped = problem["reached_iteration_cap"] == "True" and not met
    prior.require(met or capped, f"Unexpected stored termination: {sid}")
    lam = Fraction(lam)
    ai, da = prior.as_integer_array(A)
    bi, db = prior.as_integer_array(b)
    ci, dc = prior.as_integer_array(C) if C.size else (None, None)
    ep, dep, lep = operator_image(ai, da, ci, dc, endpoint)
    wi, dwi, lw = operator_image(ai, da, ci, dc, stored_witness)
    rho_x = get_residual(ep, dep, bi, db)
    rho_w = get_residual(wi, dwi, bi, db)
    old_rho = Fraction(int(binding["exact_residual_numerator"]), int(binding["exact_residual_denominator"]))
    prior.require(rho_w == old_rho and rho_w < lam and lw > 0, f"Nonzero strict witness: {sid}")

    # Move the stored certified witness towards zero. The objective decrease
    # equals h*lw, and the increase in its residual is at most h*||L(W)||max.
    # Choose a dyadic h so the scaled-point residual can also be evaluated exactly.
    image_norm = norm_max(wi, dwi)
    h = Fraction(1, 2)
    while h * image_norm > (lam - rho_w) / 2:
        h /= 2
    scaled_rho = get_residual((h.denominator - h.numerator)*wi, h.denominator*dwi, bi, db)
    prior.require(scaled_rho <= rho_w + h*image_norm < lam and h*lw > 0,
                  f"Strictly better feasible competitor: {sid}")
    b_rounding = None
    if ci is not None:
        d = max(da, dc, db)
        b_rounding = norm_max(ai*(d//da)-ci*(d//dc)-bi*(d//db), d)
    excess = max(Fraction(0), rho_x - lam)
    row = dict(solve_id=sid, task=problem["task"], p=len(b), checkpoint_id=problem["checkpoint_id"],
               checkpoint_path=problem["checkpoint_path"], checkpoint_sha256=problem["checkpoint_sha256"],
               data_sha256=problem["data_sha256"], A_sha256=binding["A_sha256"],
               b_sha256=binding["b_sha256"], S2_sha256=binding["S2_sha256"],
               endpoint_sha256=prior.array_hash(endpoint), witness_sha256=binding["witness_sha256"],
               lambda_exact=str(lam), feasibility_stopping_tolerance_exact=str(tol),
               ppa_status="at_guard" if capped else "met_all_three", ppa_iterations=int(float(problem["iterations"])),
               endpoint_max_residual_exact=str(rho_x), endpoint_positive_excess_exact=str(excess),
               endpoint_exactly_feasible=rho_x <= lam, endpoint_excess_below_stopping_tolerance=excess < tol,
               endpoint_l1_exact=str(lep), witness_max_residual_exact=str(rho_w), witness_strictly_feasible=rho_w < lam,
               witness_l1_exact=str(lw), shrink_fraction_h_exact=str(h),
               scaled_witness_max_residual_exact=str(scaled_rho), scaled_witness_strictly_feasible=scaled_rho < lam,
               scaled_witness_l1_exact=str((1-h)*lw), witness_objective_decrease_exact=str(h*lw),
               matrix_target_rounding_max_exact=str(b_rounding) if b_rounding is not None else "")
    return row


def counts(rows):
    return dict(problems=len(rows), positive_tolerance=len([r for r in rows if Fraction(r["lambda_exact"])>0]),
                nonzero_strict_witnesses=sum(r["witness_strictly_feasible"] and Fraction(r["witness_l1_exact"])>0 for r in rows),
                witness_strictly_suboptimal=sum(r["scaled_witness_strictly_feasible"] and
                                                 Fraction(r["witness_objective_decrease_exact"])>0 for r in rows),
                exact_feasible_endpoints=sum(r["endpoint_exactly_feasible"] for r in rows),
                positive_excess_below_stop=sum(not r["endpoint_exactly_feasible"] and
                                               r["endpoint_excess_below_stopping_tolerance"] for r in rows),
                excess_at_or_above_stop=sum(not r["endpoint_excess_below_stopping_tolerance"] for r in rows))


def compute():
    for path, digest in FROZEN.items():
        prior.require(prior.digest(ROOT/path) == digest, "Frozen source changed: "+path)
    solves = prior.read_solves()  # Checks all 360 records, including duplicate solve IDs.
    with prior.TABLE.open(encoding="utf-8", newline="") as f:
        bindings = {int(row["solve_id"]): row for row in csv.DictReader(f)}
    prior.require(set(bindings) == set(solves), "Exact certification and PPA input identities differ")
    with np.load(prior.WITNESSES, allow_pickle=False) as witnesses:
        prior.require(set(witnesses.files) == {f"solve_{sid}" for sid in solves}, "Witness coverage differs")
        rows = [certify_one(sid, solves[sid], witnesses[f"solve_{sid}"], bindings[sid]) for sid in sorted(solves)]
    attain = [r for r in rows if r["ppa_status"] == "met_all_three"]
    capped = [r for r in rows if r["ppa_status"] == "at_guard"]
    matrix = [r for r in rows if r["task"] == "D"]
    gaps = [Fraction(r["matrix_target_rounding_max_exact"]) for r in matrix]
    cap_excess = [Fraction(r["endpoint_positive_excess_exact"]) for r in capped]
    groups = {"all":counts(rows), "met_all_three":counts(attain), "at_guard":counts(capped)}
    for name, subset in [("met",attain), ("cap",capped)]:
        for task in ("D","beta"):
            groups[f"{name}_{task}"] = counts([r for r in subset if r["task"] == task])
    payload = prior.table_bytes(rows)
    import hashlib
    report = dict(scope="Exact feasible points, strictly smaller feasible witness objectives, and separate terminal PPA diagnostics for the original 149 empirical problems.",
                  arithmetic="Operations on saved binary64 inputs and arrays treated as exact dyadic rationals, using Python integers and fractions.",
                  sources=FROZEN, checker_sha256=prior.digest(Path(__file__)),
                  endpoint_csv_sha256=hashlib.sha256(payload).hexdigest(), groups=groups,
                  distinct_covariance_pairs=len({(r["A_sha256"],r["S2_sha256"]) for r in matrix}),
                  matrix_targets_with_positive_rounding_difference=sum(g>0 for g in gaps),
                  max_matrix_target_rounding_difference_exact=str(max(gaps)),
                  max_matrix_target_rounding_difference_upper=prior.upward(max(gaps)),
                  capped_min_positive_excess_lower=prior.downward(min(cap_excess)),
                  capped_max_positive_excess_upper=prior.upward(max(cap_excess)),
                  scaling_check="Use a positive dyadic h <= 1/2 with h||L(W)||max <= (lambda-rho_W)/2. The scaled witness (1-h)W remains strictly feasible and has objective smaller by h||W||1. Original PPA endpoints are evaluated separately.",
                  passed=True)
    return payload,(json.dumps(report,ensure_ascii=False,indent=2)+"\n").encode("utf-8"),report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="Write regenerated CSV and JSON.")
    args=parser.parse_args()
    table,summary,report=compute()
    for path,content in [(TABLE,table),(SUMMARY,summary)]:
        if args.write:
            path.write_bytes(content)
        else:
            prior.require(path.read_bytes()==content, f"Published results differ from exact recomputation: {path.name}")
    print(json.dumps({"passed":report["passed"],"groups":report["groups"],
                      "max_matrix_target_rounding_difference":report["max_matrix_target_rounding_difference_upper"]},indent=2))


if __name__ == "__main__":
    main()
