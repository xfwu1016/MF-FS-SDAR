"""Check strict Dantzig feasibility of the frozen principal problems.

Run from any directory with Python and NumPy. The default verifies the archived
witnesses without writing files. --generate constructs new witnesses and saves
the evidence; the singular-value cut-off only affects witness construction.
The certificate evaluates the original saved operator, target and tolerance
as dyadic rationals using arbitrary-precision integer products.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SOURCE = RESULTS / "classification_step_audit.csv"
SOURCE_SHA = "d9f8862dafebfa89b48a0da81828c4866d8060ea25bae95f979ba2cddd61e011"
WITNESSES = RESULTS / "feasibility35_witnesses.npz"
TABLE = RESULTS / "feasibility35_witnesses.csv"
SUMMARY = RESULTS / "feasibility35_summary.json"
CUTOFF = 1e-13


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array_hash(a):
    h = hashlib.sha256()
    a = np.ascontiguousarray(a, dtype="<f8")
    h.update(str(tuple(a.shape)).encode("ascii") + b":")
    h.update(a.tobytes())
    return h.hexdigest()


def as_integer_array(a):
    """Return (integer array, positive common denominator), without rounding."""
    fractions = [float(x).as_integer_ratio() for x in a.flat]
    denominator = max(q for _, q in fractions)
    integers = [n * (denominator // q) for n, q in fractions]
    return np.array(integers, dtype=object).reshape(a.shape), denominator


def exact_residual(A, b, C, x):
    ai, da = as_integer_array(A)
    bi, db = as_integer_array(b)
    xi, dx = as_integer_array(x)
    if C.size:
        ci, dc = as_integer_array(C)
        image = (ai @ xi) @ ci + (ci @ xi) @ ai
        dimage = 2 * da * dc * dx
    else:
        image = ai @ xi
        dimage = da * dx
    d = max(dimage, db)
    numerators = image * (d // dimage) - bi * (d // db)
    return Fraction(max(abs(v) for v in numerators.flat), d)


def upward(fraction):
    number = float(fraction)
    return number if Fraction(number) >= fraction else math.nextafter(number, math.inf)


def downward(fraction):
    number = float(fraction)
    return number if Fraction(number) <= fraction else math.nextafter(number, -math.inf)


def numerical_rank(a):
    e = np.abs(np.linalg.eigvalsh(a))
    return int(np.count_nonzero(e > CUTOFF * np.max(e)))


def make_witness(A, b, C):
    a_inverse = np.linalg.pinv(A, rcond=CUTOFF, hermitian=True)
    if C.size:
        x = np.linalg.pinv(C, rcond=CUTOFF, hermitian=True) - a_inverse
        return (x + x.T) * .5
    return a_inverse @ b


def read_solves():
    require(digest(SOURCE) == SOURCE_SHA, "Frozen principal audit has changed")
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {}
    bound_fields = ("task", "data_sha256", "checkpoint_id", "checkpoint_path",
                    "checkpoint_sha256", "lambda", "converged_all_three")
    for r in rows:
        sid = int(r["solve_id"])
        require(r["solution_route"] == "pure_fixed_parameter_ppa" and r["used_lp"] == "False",
                f"Unexpected original solve route, {sid}")
        if sid in by_id:
            require(all(r[k] == by_id[sid][k] for k in bound_fields), f"Conflicting identities, {sid}")
        else:
            by_id[sid] = r
    require(len(rows) == 360 and len(by_id) == 149, "Incomplete principal audit")
    return by_id


def check_input(sid, row):
    path = (ROOT / row["checkpoint_path"]).resolve()
    require(path.is_relative_to(ROOT) and digest(path) == row["checkpoint_sha256"],
            f"Original checkpoint checksum mismatch, {sid}")
    with np.load(path, allow_pickle=False) as z:
        A, b, C = (z[k] for k in ("A", "b", "S2"))
        lam = float(z["lam"])
        require(math.isclose(lam, float(row["lambda"]), rel_tol=1e-14) and lam > 0,
                f"Exact checkpoint tolerance disagrees with rounded audit, {sid}")
        require(int(z["iterations"]) == int(float(row["iterations"])), f"Wrong endpoint, {sid}")
        require(bool(z["converged"]) == (row["converged_all_three"] == "True"),
                f"Endpoint flag mismatch, {sid}")
        if "problem_id" in z:
            require(str(z["problem_id"].item()) == row["checkpoint_id"], f"Wrong rerun id, {sid}")
        else:
            require(path.stem == row["checkpoint_id"], f"Wrong retained id, {sid}")
    p = int(row["p"])
    require(all(z.dtype == np.float64 and np.isfinite(z).all() for z in (A,b,C)),
            f"Inputs must contain finite doubles, {sid}")
    require(A.shape == (p,p) and np.array_equal(A,A.T), f"Invalid symmetric operator, {sid}")
    if row["task"] == "D":
        require(C.shape == (p,p) and np.array_equal(C,C.T) and np.array_equal(A-C,b),
                f"Matrix covariance or target mismatch, {sid}")
    else:
        require(row["task"] == "beta" and b.shape == (p,) and C.size == 0, f"Invalid vector task, {sid}")
    return A,b,C,lam


def table_bytes(rows):
    stream = io.StringIO(newline="")
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return stream.getvalue().encode("utf-8")


def record_group(items):
    return dict(
        solves=len(items),
        strictly_feasible=sum(item["strictly_feasible"] for item in items),
        capped_ppa=sum(item["ppa_at_guard_without_all_targets"] for item in items),
        max_exact_residual_rounded_up=max(item["residual_upper"] for item in items),
        max_exact_residual_over_lambda_rounded_up=max(item["residual_over_lambda_upper"] for item in items),
        min_exact_slack_rounded_down=min(item["slack_lower"] for item in items))


def run(generate):
    solves = read_solves()
    if generate:
        witnesses = {}
        for sid,row in sorted(solves.items()):
            A,b,C,_ = check_input(sid,row)
            witnesses[f"solve_{sid}"] = make_witness(A,b,C)
        np.savez_compressed(WITNESSES, **witnesses)
    table = []
    with np.load(WITNESSES, allow_pickle=False) as witnesses:
        require(set(witnesses.files) == {f"solve_{sid}" for sid in solves}, "Wrong witness set")
        for sid,row in sorted(solves.items()):
            A,b,C,lam = check_input(sid,row)
            x = witnesses[f"solve_{sid}"]
            require(x.shape == b.shape and x.dtype == np.float64 and np.isfinite(x).all(),
                    f"Invalid witness, {sid}")
            if C.size:
                require(np.array_equal(x,x.T), f"Matrix witness is asymmetric, {sid}")
            rho = exact_residual(A,b,C,x)
            tol = Fraction(lam)
            capped = row["reached_iteration_cap"] == "True" and row["converged_all_three"] == "False"
            table.append(dict(solve_id=sid, task=row["task"], p=len(b),
                    data_sha256=row["data_sha256"], checkpoint_id=row["checkpoint_id"],
                    checkpoint_path=row["checkpoint_path"], checkpoint_sha256=row["checkpoint_sha256"],
                    A_sha256=array_hash(A), b_sha256=array_hash(b), S2_sha256=array_hash(C),
                    witness_sha256=array_hash(x), checkpoint_lambda=lam,
                    numeric_rank_A=numerical_rank(A), numeric_rank_S2=numerical_rank(C) if C.size else "",
                    exact_residual_numerator=rho.numerator, exact_residual_denominator=rho.denominator,
                    residual_upper=upward(rho), residual_over_lambda_upper=upward(rho/tol),
                    slack_lower=downward(tol-rho), strictly_feasible=rho < tol,
                    ppa_at_guard_without_all_targets=capped))
    table_payload = table_bytes(table)
    A = np.diag([1.,0.])
    C = np.eye(2)
    example_rho = exact_residual(A,A-C,C,np.zeros((2,2)))
    require(example_rho == 1, "Counterexample upper bound failed")
    # For v=e2, v'Av=0, |v'(A-C)v|=1 and ||v||_1=1. Thus 1 is also the lower bound.
    report = dict(
        passed=all(r["strictly_feasible"] for r in table),
        scope="Feasibility of the exact empirical problems with archived binary64 coefficients. These post-hoc witnesses are neither optimisation solutions nor new PPA iterates.",
        recipe="Symmetrised difference of covariance pseudoinverses for D. Covariance pseudoinverse times b for beta. The relative spectral cut-off of 1e-13 constructs a candidate only.",
        certificate="Convert every stored entry of A,b,S2 and the saved candidate to a dyadic rational. Compute both complete covariance products (or the vector product) with arbitrary-precision integers. Compare the exact entrywise maximum residual with the exact saved tolerance. Report outward-rounded decimal bounds.",
        strict_feasibility_consequence="A strictly feasible point gives a nonempty feasible set. For the finite-dimensional polyhedral Dantzig program with entrywise l1 objective this also gives an attained optimum and a dual multiplier. It gives neither PPA attainment nor optimiser accuracy.",
        algebra={"zero_tolerance":"For positive semidefinite A,C, L(D)=A-C is solvable exactly iff ker(A)=ker(C). Testing both sides against vv^T for v in ker(A) forces v in ker(C); interchange A,C. Conversely, with common range projector P, choose D=C^dagger-A^dagger, giving ADC=CDA=A-C.",
                 "regression":"range(X^T X)=range(X^T), hence X^T y always lies in the range of its Gram operator.",
                 "necessary_bound":"For nonzero v in ker(A), lambda >= v^T C v / ||v||_1^2 is necessary; interchanging the class covariances gives the other bound.",
                 "example":"A=diag(1,0), C=I2. The (2,2) entry of the operator is zero for every D and the target entry is -1. D=0 attains the minimum possible maximum residual.",
                 "exact_example_min_residual":int(example_rho)},
        principal=record_group(table),
        matrix=record_group([r for r in table if r["task"] == "D"]),
        vector=record_group([r for r in table if r["task"] == "beta"]),
        capped=record_group([r for r in table if r["ppa_at_guard_without_all_targets"]]),
        capped_solve_ids=[r["solve_id"] for r in table if r["ppa_at_guard_without_all_targets"]],
        input_csv_sha256=SOURCE_SHA, witnesses_npz_sha256=digest(WITNESSES),
        witnesses_csv_sha256=hashlib.sha256(table_payload).hexdigest(),
        checker_sha256=digest(Path(__file__)),
        checksum_definition="SHA-256 over ASCII tuple shape plus ':' plus little-endian C-order binary64 bytes for individual arrays, and unmodified bytes for files.",
        run="python code/audit_feasibility35.py (read-only verification); add --generate to reconstruct candidates before verification.")
    if generate:
        TABLE.write_bytes(table_payload)
        SUMMARY.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n", encoding="utf-8")
    else:
        require(TABLE.read_bytes() == table_payload, "CSV disagrees with exact recomputation")
        require(json.loads(SUMMARY.read_text(encoding="utf-8")) == report, "Summary disagrees with certificates")
    print(json.dumps({k:report[k] for k in ("passed","principal","matrix","vector","capped")}, indent=2))
    return report["passed"]


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--generate", action="store_true", help="construct and store candidates and results")
    raise SystemExit(0 if run(args.parse_args().generate) else 1)
