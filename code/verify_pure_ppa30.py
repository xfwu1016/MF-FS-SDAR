"""Independent evidence check for the 19 zero-start, fixed-parameter PPA repeats.

This file does not import the runner or any solver/refinement module. It uses the
original two-sided operator on full matrices, even when the production kernel
exploits symmetry. A completed experiment may contain unmet numerical targets.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PACKAGED_INPUTS = ROOT / "frozen_inputs" / "revision29" / "results"
FROZEN_RESULTS = PACKAGED_INPUTS if PACKAGED_INPUTS.is_dir() else ROOT.parent / "revision29" / "results"
ORIGINAL_AUDIT_SHA256 = "88c0c2857d19fff861e09aea7fc2dc2c274ab22f502a208f41113c3a6c998bb8"
HISTORICAL_SWITCH_SHA256 = "4a853d0a7d9ad65bc67b1c54975d22c3ea194ea7561533314fb78d5712b0a77f"
STEP_TOL, OBJ_TOL = 5e-4, 1e-3
FIRST_GUARD = 2_000_000
ROUTES = {"ppa_then_active_column_lp_then_verified_ppa_tail": "D",
          "ppa_then_vector_lp_then_verified_ppa_tail": "beta"}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def numbers_match(actual, expected, message, atol=2e-9, rtol=5e-11):
    a, e = np.asarray(actual), np.asarray(expected)
    require(a.shape == e.shape and np.all(np.isfinite(a)) and np.all(np.isfinite(e))
            and np.allclose(a, e, atol=atol, rtol=rtol), message)


def reference_rows():
    audit_path = FROZEN_RESULTS / "classification_step_audit.csv"
    require(sha(audit_path) == ORIGINAL_AUDIT_SHA256, "The frozen R29 audit has changed")
    with audit_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[row["solve_id"]].append(row)
    require(len(rows) == 360 and len(groups) == 149, "Frozen audit denominator")
    unique = [items[0] for items in groups.values()]
    for group in groups.values():
        for key in ("task", "data_sha256", "lambda", "checkpoint_sha256", "checkpoint_id", "solution_route"):
            require(len({r[key] for r in group}) == 1, f"Ambiguous legacy solve binding: {key}")
        group[0]["_historical_stages"] = [r["stage"] for r in group]
    selected = {r["checkpoint_id"]: r for r in unique if r["solution_route"] in ROUTES}
    require(Counter(r["solution_route"] for r in unique) == {
        "pure_fixed_parameter_ppa": 130, list(ROUTES)[0]: 15, list(ROUTES)[1]: 4},
        "Selection must contain all and only prior mixed solves")
    require(len(selected) == 19, "Duplicate checkpoint in the selected 19")
    return selected


def reference_problem(row):
    path = FROZEN_RESULTS / "continuation_states" / (row["checkpoint_id"] + ".npz")
    require(sha(path) == row["checkpoint_sha256"], "Frozen input checkpoint hash")
    # The only arrays read from a historical LP-assisted checkpoint are problem
    # coefficients. Its primal, residual and multiplier states are never read.
    with np.load(path, allow_pickle=False) as old:
        A, b, S2 = (np.asarray(old[k], dtype=np.float64) for k in ("A", "b", "S2"))
        lam, mu, eta = (float(old[k].item()) for k in ("lam", "mu", "eta"))
    matrix = row["task"] == "D"
    require(row["task"] == ROUTES[row["solution_route"]] and A.shape == (70, 70)
            and b.shape == ((70, 70) if matrix else (70,))
            and (S2.shape == A.shape if matrix else S2.size == 0), "Input dimensions/route")
    require(all(np.all(np.isfinite(x)) for x in (A, b, S2)), "Non-finite problem data")
    if matrix:
        for x in (A, b, S2):
            require(np.array_equal(x, x.T), "Historical matrix input is not exactly symmetric")
    upper = float(np.linalg.norm(A, 2))
    if matrix:
        upper *= float(np.linalg.norm(S2, 2))
    numbers_match([lam, mu, eta, upper],
                  [float(row[k]) for k in ("lambda", "mu", "eta", "operator_upper_bound")],
                  "Frozen problem or safe-step parameters", atol=2e-13, rtol=2e-13)
    numbers_match([mu, eta], [1 / max(upper, 1e-12), 1.01 * max(upper, 1e-12)],
                  "Analytic safe-step formula", atol=2e-13, rtol=2e-13)
    require(eta - mu * upper**2 > 0, "Strict sufficient step margin")
    return A, b, S2, lam, mu, eta


def apply_op(v, problem, adjoint=False):
    A, _, S2 = problem[:3]
    if S2.size:
        return ((A @ v) @ S2 + (S2 @ v) @ A) * 0.5
    return (A.T if adjoint else A) @ v


def original_update(previous, problem):
    x, z, u = previous
    _, b, _, lam, mu, eta = problem
    arg = x + apply_op(u, problem, adjoint=True) / eta
    xn = np.sign(arg) * np.maximum(np.abs(arg) - 1.0 / eta, 0.0)
    zn = np.clip(z - u / mu, -lam, lam)
    residual = apply_op(x, problem) - z - b
    residual_new = apply_op(xn, problem) - zn - b
    return xn, zn, u - 0.5 * mu * (2 * residual_new - residual)


def diagnostics(state, previous, problem):
    x, z, u = state
    _, b, _, lam, _, _ = problem
    step = math.sqrt(sum(float(np.sum((q - p)**2)) for q, p in zip(state, previous)))
    feasibility = max(0.0, float(np.max(np.abs(apply_op(x, problem) - b))) - lam)
    dual = -u / max(1.0, float(np.max(np.abs(apply_op(-u, problem, adjoint=True)))))
    primal_obj = float(np.abs(x).sum())
    dual_obj = -float(np.sum(dual * b)) - lam * float(np.abs(dual).sum())
    gap = abs(primal_obj - dual_obj) / max(1.0, abs(primal_obj), abs(dual_obj))
    require(float(np.max(np.abs(apply_op(dual, problem, adjoint=True)))) <= 1 + 2e-10,
            "Independently projected dual is not feasible")
    return {"step": step, "feasibility": feasibility, "objective_difference": gap,
            "l1_objective": primal_obj, "dual_lower_bound": dual_obj,
            "targets_met": bool(step < STEP_TOL and feasibility < STEP_TOL and gap <= OBJ_TOL)}


def replay_prefix(problem, iterations):
    state = tuple(np.zeros_like(problem[1]) for _ in range(3))
    for _ in range(iterations):
        state = original_update(state, problem)
    return state


# This is the exact production program inspected independently. Its worker
# reads only A,b,S2,lam,mu,eta from the old checkpoint. Its only nonzero-state
# input is a same-problem, same-runner continuation of its own checkpoint.
AUDITED_RUNNER_SHA = "faf6ff85c26684bf7e08c459fa8872174eb3fe5b10939aadf07f5408924844e7"
ROUTE = "zero_start_fixed_parameter_ppa"
RUN = RESULTS / "pure_ppa30"
DIAG_FIELDS = ("step", "feasibility", "objective_difference", "l1_objective",
               "dual_feasible_lower_bound")
RECORDED_INTERRUPTION = {
    ("88a416ab314be8d0296a023aaf76ea74de5a37c83d08a0fdc536b34e20fd4626", 7_230_000):
        ("beta_7230000_status_permission", "90c43477b4998f6bae86d425286cae5f97b9bab791cb4722622cb4af1c2d14f2"),
}
ARCHIVED_INTERRUPTED_TRAJECTORY_2M_SHA = "a293282814b86c4686a9644f8f2a9d799122d9f1bb671a6ef4c329f0e3674b8c"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def state_digest(state):
    h = hashlib.sha256()
    for field in state:
        h.update(np.asarray(field, dtype="<f8", order="C").tobytes(order="C"))
    return h.hexdigest()


def verify_manifest(rows, directory=RUN):
    manifest = read_json(directory / "manifest.json")
    source_hash = sha(ROOT / "code" / "run_pure_ppa30.py")
    require(manifest["runner_sha256"] == source_hash == AUDITED_RUNNER_SHA,
            "Execution-source hash differs from the independently inspected runner")
    require(manifest["source_audit_sha256"] == ORIGINAL_AUDIT_SHA256
            and manifest["solution_route"] == ROUTE and manifest["initialisation"] == "x=z=u=0"
            and manifest["iteration_cap"] >= FIRST_GUARD and manifest["tolerance"] == STEP_TOL
            and manifest["objective_tolerance"] == OBJ_TOL and manifest["BLAS_threads_per_worker"] == 1,
            "Run design or source changed")
    jobs = {job["problem_id"]: job for job in manifest["problems"]}
    require(len(jobs) == len(manifest["problems"]) == 19 and jobs.keys() == rows.keys(),
            "Manifest must be exactly the 19 frozen mixed-route problems")
    for pid, job in jobs.items():
        row = rows[pid]
        require(str(job["solve_id"]) == row["solve_id"] and job["task"] == row["task"]
                and job["experiment"] == row["stage"].split("/")[0]
                and job["source_checkpoint_sha256"] == row["checkpoint_sha256"]
                and job["data_sha256"] == row["data_sha256"]
                and job["stages"] == row["_historical_stages"]
                and float(job["regularisation_constant"]) == float(row["cD" if row["task"] == "D" else "cB"]),
                "Manifest problem binding, tuning constant or repeated-use labels")
        numbers_match([job[k] for k in ("lam", "mu", "eta")],
                      [float(row[k]) for k in ("lambda", "mu", "eta")],
                      "Manifest inputs", atol=0.0, rtol=0.0)
    return manifest, jobs


def audit_events(folder, zero_hash, partial, caps):
    path = folder / "events.jsonl"
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n") and partial:
        raw = raw.rpartition(b"\n")[0]
    events = [json.loads(line) for line in raw.splitlines() if line]
    if not events and partial:
        return {}, []
    require(bool(events) and events[0]["event"] == "zero_initialisation", "Missing zero-origin event")
    previous_i, previous_hash, previous_seconds = 0, zero_hash, 0.0
    logs, resumes = {}, []
    for index, e in enumerate(events):
        require(e["problem_id"] == folder.name and e["runner_sha256"] == AUDITED_RUNNER_SHA,
                "Problem/source identity in event chain")
        i = int(e["iterations"])
        if e["event"] == "zero_initialisation":
            require(i == 0 and index == 0 and e["state_sha256"] == zero_hash
                    and e["solution_route"] == ROUTE, "Unexpected additional zero start")
            continue
        if e["event"] == "resume":
            require(i == previous_i and e["state_sha256"] == previous_hash
                    and i in logs and e["checkpoint_sha256"] == logs[i]["checkpoint_sha256"]
                    and e["solve_seconds"] == logs[i]["solve_seconds"],
                    "Restart did not load the last recorded checkpoint")
            resumes.append(i)
            continue
        require(e["event"] == "checkpoint"
                and e["previous_checkpoint_iteration"] == previous_i
                and e["previous_checkpoint_state_sha256"] == previous_hash,
                "Broken iteration/hash chain")
        require((i == 0 and not logs) or (previous_i < i <= caps[-1]), "Checkpoint order")
        require(all(math.isfinite(e[k]) for k in (*DIAG_FIELDS, "solve_seconds"))
                and min(e["step"], e["feasibility"], e["objective_difference"], e["l1_objective"]) >= 0,
                "Invalid checkpoint scalar")
        require(e["solve_seconds"] >= previous_seconds, "Accumulated timing runs backwards")
        met = (i > 0 and e["step"] < STEP_TOL and e["feasibility"] < STEP_TOL
               and e["objective_difference"] <= OBJ_TOL)
        require(bool(e["converged"]) == met, "Logged acceptance disagrees with metrics")
        require(not logs or not logs[previous_i]["converged"], "Continuation after documented acceptance")
        expected_reason = ("zero_initialisation" if i == 0 else "converged" if met else
                           "iteration_cap" if i in caps else "zero_prefix_300" if i == 300 else "periodic")
        require(e["reason"] == expected_reason, "Inconsistent event reason")
        if i != 0:
            next_due = 300 if previous_i == 0 else (previous_i // 10000 + 1) * 10000
            require(i == next_due or (met and i <= next_due), "Missing scheduled checkpoint")
        logs[i] = e
        previous_i, previous_hash, previous_seconds = i, e["state_sha256"], e["solve_seconds"]
    for cap in caps[:-1]:
        if previous_i > cap:
            require(cap in resumes and logs[cap]["reason"] == "iteration_cap",
                    "A former cap was crossed without resuming its saved unmet endpoint")
    return logs, resumes


def inspect_snapshot(path, log, row, problem, zero_hash, check_history, caps):
    # Read once: latest.npz can be atomically replaced while a partial audit is running.
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == log["checkpoint_sha256"],
            "Checkpoint file hash differs from persistence event: " + str(path))
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        def field(key):
            return data[key].item()
        i = int(field("iterations"))
        require(i == log["iterations"] and field("initialisation") == "x=z=u=0"
                and field("solution_route") == ROUTE and field("problem_id") == row["checkpoint_id"]
                and field("source_checkpoint_sha256") == row["checkpoint_sha256"]
                and field("runner_sha256") == AUDITED_RUNNER_SHA
                and field("iteration_cap") == next(cap for cap in caps if i <= cap) and field("tolerance") == STEP_TOL
                and field("objective_tolerance") == OBJ_TOL, "Snapshot provenance or numerical rule")
        for key, value in zip(("A", "b", "S2", "lam", "mu", "eta"), problem):
            require(np.array_equal(data[key], value), f"Changed {key} at {path.name}")
        state = tuple(data[k] for k in ("x", "z", "u"))
        previous = tuple(data["previous_" + k] for k in ("x", "z", "u"))
        shape = problem[1].shape
        require(all(q.shape == shape and q.dtype == np.float64 and np.all(np.isfinite(q))
                    for q in (*state, *previous)), "Invalid numerical state")
        if problem[2].size:
            require(all(np.array_equal(q, q.T) for q in (*state, *previous)),
                    "Symmetry no longer holds for an optimised matrix state")
        require(field("zero_state_sha256") == zero_hash, "Zero-state hash")
        for key, expected in [("state_sha256", state_digest(state)),
                              ("previous_iterate_state_sha256", state_digest(previous)),
                              ("previous_checkpoint_state_sha256", log["previous_checkpoint_state_sha256"]),
                              ("previous_checkpoint_iteration", log["previous_checkpoint_iteration"])]:
            require(field(key) == expected == log[key], f"State/chain identity: {key}")
        prefix_error = None
        if i == 0:
            require(all(np.count_nonzero(q) == 0 for q in (*state, *previous)), "Initial state is not zero")
            error = 0.0
        else:
            exact = original_update(previous, problem)
            error = max(float(np.max(np.abs(actual - expected))) for actual, expected in zip(state, exact))
            for actual, expected in zip(state, exact):
                numbers_match(actual, expected, "Last full-operator PPA transition", atol=5e-10, rtol=3e-12)
            if i == 300:
                replayed = replay_prefix(problem, 300)
                prefix_error = max(float(np.max(np.abs(actual - expected))) for actual, expected in zip(state, replayed))
                for actual, expected in zip(state, replayed):
                    numbers_match(actual, expected, "Production step 300 versus full independent zero-start replay",
                                  atol=5e-10, rtol=3e-12)
        info = diagnostics(state, previous, problem)
        values = [info["step"], info["feasibility"], info["objective_difference"],
                  info["l1_objective"], info["dual_lower_bound"]]
        numbers_match(values, [field(k) for k in DIAG_FIELDS], "Stored independent endpoint diagnostics")
        numbers_match(values, [log[k] for k in DIAG_FIELDS], "Logged independent endpoint diagnostics")
        require(bool(field("converged")) == bool(log["converged"]) == (i > 0 and info["targets_met"]),
                "Final decision differs from original-operator independent diagnostics")
        require(field("checkpoint_reason") == log["reason"] and field("solve_seconds") == log["solve_seconds"],
                "Checkpoint log/timing binding")
        if check_history:
            h = data["history"]
            require(h.ndim == 2 and h.shape[1] == 6 and len(h) >= 1 and h[0, 0] == 0 and h[-1, 0] == i
                    and np.isfinite(h).all() and np.all(np.diff(h[:, 0]) > 0)
                    and np.all(h[:, 0] == h[:, 0].astype(np.int64)), "Incomplete/malformed diagnostics history")
            scheduled = np.arange(0, i + 1, 50, dtype=np.int64)
            require(np.isin(scheduled, h[:, 0], assume_unique=True).all(), "Missing periodic history")
            accepted = (h[:, 0] > 0) & (h[:, 1] < STEP_TOL) & (h[:, 2] < STEP_TOL) & (h[:, 3] <= OBJ_TOL)
            require(not np.any(accepted[:-1]) and accepted[-1] == (i > 0 and info["targets_met"]),
                    "History contains an earlier accepted iterate or disagrees with the endpoint")
            numbers_match(h[-1, 1:], values, "History endpoint and original-operator diagnostics")
        return {**info, "iterations": i, "checkpoint_sha256": log["checkpoint_sha256"],
                "state_sha256": log["state_sha256"], "original_transition_max_abs_error": error,
                "checkpoint_solve_seconds": field("solve_seconds"), "prefix_endpoint_max_abs_error": prefix_error}


def historical_switch_rows(rows):
    p = FROZEN_RESULTS / "reviewer2_scope_audit" / "pre_lp_diagnostics_19.csv"
    require(sha(p) == HISTORICAL_SWITCH_SHA256, "Historical switch data changed")
    with p.open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    switches = {r["checkpoint_id"]: r for r in all_rows}
    require(len(all_rows) == 19 and switches.keys() == rows.keys(), "Historical switch cohort")
    for pid, r in switches.items():
        require(r["solve_id"] == rows[pid]["solve_id"] and r["task"] == rows[pid]["task"]
                and r["all_three_met"] == "False" and r["full_pre_lp_state_preserved"] == "False",
                "Historical switch identity or provenance")
    return switches


def prior_stages(rows, current_cap):
    base = RUN / "stage_audits"
    stages = {}
    for d in base.glob("stage_*"):
        if not d.is_dir():
            continue
        cap = int(d.name.removeprefix("stage_"))
        if cap >= current_cap:
            continue
        m, _ = verify_manifest(rows, d)
        require(m["iteration_cap"] == cap, "Frozen stage manifest budget")
        summary = read_json(d / "run_summary.json")
        require(summary["tasks"] == len(summary["results"]) == 19 and
                {r["problem_id"] for r in summary["results"]} == rows.keys(), "Frozen stage denominator")
        stages[cap] = d
    caps = sorted([*stages, current_cap])
    require(caps[0] == FIRST_GUARD, "A later stage lacks the original two-million-step freeze")
    if stages:
        protocol = read_json(RUN / "budget_protocol.json")
        require(protocol["initial_iteration_cap"] == FIRST_GUARD and protocol["runner_sha256"] == AUDITED_RUNNER_SHA,
                "Stage protocol origin or source differs")
        if "final_authorised_iteration_cap" in protocol:
            require(current_cap <= protocol["final_authorised_iteration_cap"], "Run exceeds its recorded final guard")
        registered = {r["iteration_cap"]: r for r in protocol["stage_history"] if r["iteration_cap"] < current_cap}
        require(registered.keys() == stages.keys(), "A registered stage is absent from the freeze")
        for old_cap, new_cap in zip(caps, caps[1:]):
            decisions = [r for r in protocol["budget_decisions"]
                         if r.get("from_iteration_cap") == old_cap and r.get("to_iteration_cap") == new_cap]
            require(len(decisions) == 1, "No unique recorded uniform stage extension")
            decision = decisions[0]
            require(decision["fixed_parameters"] is True and decision["no_LP"] is True
                    and decision["runner_sha256"] == AUDITED_RUNNER_SHA
                    and decision["continued_unmet_tasks"] == registered[old_cap]["guard_unmet"]
                    and decision["already_passed_tasks_retained"] == registered[old_cap]["converged"],
                    "An extension differs from the frozen previous-stage outcomes")
        for cap, d in stages.items():
            entry = registered[cap]
            require(sha(d / "manifest.json") == entry["manifest_sha256"]
                    and sha(d / "run_summary.json") == entry["run_summary_sha256"]
                    and sha(d / "audit.csv") == entry["audit_sha256"], "Stage protocol digest mismatch")
    return caps, stages


def verify_interruption(row, problem, zero_hash, caps, logs, iteration, recovered):
    pid = row["checkpoint_id"]
    name, expected_hash = RECORDED_INTERRUPTION[pid, iteration]
    incident = RUN / "incidents" / name
    observed = read_json(incident / "incident_observation.json")
    frozen_events = (incident / "events.jsonl").read_bytes()
    current_events = (RUN / pid / "events.jsonl").read_bytes()
    require(current_events.startswith(frozen_events), "Incident event history differs from the production prefix")
    records = [json.loads(line) for line in frozen_events.splitlines()]
    e = logs[iteration]
    require(records[-1] == e == observed["last_checkpoint_event"] == read_json(incident / "status.tmp.json")
            and e["checkpoint_sha256"] == expected_hash and e["reason"] == "periodic"
            and observed["problem_id"] == pid and observed["source_runner_sha256"] == AUDITED_RUNNER_SHA
            and observed["last_persisted_iteration"] == iteration, "Frozen interruption identity")
    for file_name, entry in observed["files"].items():
        require(sha(incident / file_name) == entry["sha256"], "Changed incident evidence: " + file_name)
    failures = [json.loads(line) for line in (incident / "failures.jsonl").read_bytes().splitlines()]
    require(any(f["problem_id"] == pid and "PermissionError" in f["error"] for f in failures),
            "Frozen failure log does not identify this worker")
    anchor = next(e0 for e0 in reversed(records) if e0["event"] == "resume")
    require(anchor == observed["resume_event"] and anchor["iterations"] in caps
            and anchor["solve_seconds"] == logs[anchor["iterations"]]["solve_seconds"], "Interrupted segment time base")
    checkpoint_duration = (iteration - anchor["iterations"]) / e["mean_iterations_per_second"]
    known_io = checkpoint_duration - (e["solve_seconds"] - anchor["solve_seconds"])
    require(known_io >= 0 and math.isclose(known_io, observed["known_interruption_checkpoint_io_seconds"],
                                           rel_tol=0, abs_tol=2e-12), "Measured interrupted checkpoint write interval")
    q = inspect_snapshot(incident / "latest.npz", e, row, problem, zero_hash, True, caps)
    if recovered:
        after = current_events[len(frozen_events):].splitlines()
        require(bool(after), "Missing incident recovery event")
        resume = json.loads(after[0])
        require(resume["event"] == "resume" and resume["iterations"] == iteration
                and resume["checkpoint_sha256"] == expected_hash and resume["state_sha256"] == q["state_sha256"]
                and resume["solve_seconds"] == q["checkpoint_solve_seconds"], "Recovery differs from frozen full state")
    return dict(iterations=iteration, checkpoint_sha256=expected_hash, state_sha256=q["state_sha256"],
                step=q["step"], feasibility=q["feasibility"], objective_difference=q["objective_difference"],
                original_transition_max_abs_error=q["original_transition_max_abs_error"],
                recovered=recovered, known_checkpoint_io_seconds=known_io,
                unmeasured_overhead=observed["unmeasured_overhead"])


def verify_problem(row, job, switch, partial, caps, stages):
    pid = job["problem_id"]
    folder = RUN / pid
    problem = reference_problem(row)
    zero_hash = state_digest(tuple(np.zeros_like(problem[1]) for _ in range(3)))
    info = dict(problem_id=pid, solve_id=int(row["solve_id"]), task=row["task"],
                experiment=job["experiment"], data_sha256=row["data_sha256"],
                source_checkpoint_sha256=row["checkpoint_sha256"], lam=problem[3],
                mu=problem[4], eta=problem[5], zero_state_sha256=zero_hash)
    if not (folder / "events.jsonl").is_file():
        require(partial, f"No run for {pid}")
        return dict(info, status="not_started", iterations=0)
    v = read_json(folder / "validation.json")
    require(v["passed"] and v["steps"] == 300 and v["zero_start"] and v["problem_id"] == pid
            and v["runner_sha256"] == AUDITED_RUNNER_SHA and 0 <= v["relative_to_max_state"] <= 1e-10,
            "Production equivalence validation")
    blas_pools = [p for p in v["threadpools"] if p["user_api"] == "blas"]
    require(blas_pools and all(p["num_threads"] == 1 for p in blas_pools), "BLAS thread cap")
    # Terminal metadata are published after the corresponding persisted event.
    # Read them first, so a partial audit never pairs a new result with an old log.
    result_path = folder / "result.json"
    r = read_json(result_path) if result_path.is_file() else None
    logs, resumes = audit_events(folder, zero_hash, partial, caps)
    switch_k = int(switch["ordinary_ppa_iterations"])
    info.update(historical_switch_iteration=switch_k, switch_scalar_max_abs_difference=None)
    if switch_k in logs:
        old = [float(switch[key]) for key in ("step", "feasibility", "normalised_objective_difference")]
        new = [logs[switch_k][key] for key in ("step", "feasibility", "objective_difference")]
        numbers_match(old, new, "Three historical pre-LP diagnostics at the original switch budget",
                      atol=1e-8, rtol=1e-8)
        info["switch_scalar_max_abs_difference"] = max(abs(a - b) for a, b in zip(old, new))
    terminal = r is not None and (r["status"] == "converged" or r["iterations"] == caps[-1])
    if not logs:
        require(partial and not terminal, "Missing checkpoint events")
        return dict(info, status="in_progress", iterations=0)
    last = max(logs)
    require(len(set(resumes)) == len(resumes), "Duplicate resume at a checkpoint")
    extra_resumes = set(resumes) - set(caps[:-1])
    require(all((pid, i) in RECORDED_INTERRUPTION for i in extra_resumes), "Unregistered non-budget restart")
    incidents = []
    for (who, i), (name, _) in RECORDED_INTERRUPTION.items():
        # A fresh rerun with no interruption has a different time-stamped 2M
        # checkpoint. The archived original must account for its observed fault.
        archived_original = logs.get(FIRST_GUARD, {}).get("checkpoint_sha256") == ARCHIVED_INTERRUPTED_TRAJECTORY_2M_SHA
        has_evidence = (RUN / "incidents" / name / "incident_observation.json").is_file()
        if who == pid and i in logs and (archived_original or i in extra_resumes or has_evidence):
            require(partial or i in extra_resumes, "Interrupted trajectory has no registered recovery")
            incidents.append(verify_interruption(row, problem, zero_hash, caps, logs, i, i in extra_resumes))
    recovered_io = sum(item["known_checkpoint_io_seconds"] for item in incidents if item["recovered"])
    terminal_event = logs[last]["reason"] in {"converged", "iteration_cap"}
    if terminal:
        require(terminal_event, "Missing terminal event for result")
    require(partial or terminal, "Experiment still running: " + pid)
    archive = folder / "archive"
    archived = {i: archive / f"iteration-{i:08d}.npz" for i in logs
                if i in (0, 300) or i % 50_000 == 0 or logs[i]["reason"] in ("converged", "iteration_cap")}
    require(all(p.is_file() for p in archived.values()), "Missing promised archive")
    if terminal:
        require({p.name for p in archive.glob("iteration-*.npz")} == {p.name for p in archived.values()},
                "Unexplained state archive")
        require(sha(folder / "latest.npz") == logs[last]["checkpoint_sha256"], "Terminal latest/archive mismatch")
    # For a running problem inspect its latest immutable archive. Active latest.npz
    # can advance between the event-log read and the checkpoint-file read.
    selected = sorted(archived)
    earlier, corrected_io = {}, 0.0
    for cap, d in sorted(stages.items()):
        frozen = d / "checkpoints" / pid
        old = read_json(frozen / "result.json")
        i = int(old["iterations"])
        require(i in archived and i <= cap and sha(frozen / "terminal.npz") == logs[i]["checkpoint_sha256"]
                and old["problem_id"] == pid and old["runner_sha256"] == AUDITED_RUNNER_SHA
                and old["iteration_cap"] == next(c for c in caps if i <= c)
                and old["solution_route"] == ROUTE and old["status"] == logs[i]["reason"]
                and (old["status"] == "converged" or i == cap), "Frozen stage endpoint cross-binding")
        nums = ("step", "feasibility", "objective_difference")
        numbers_match([old[k] for k in nums], [logs[i][k] for k in nums], "Frozen stage metrics")
        require(old["checkpoint_solve_seconds"] == logs[i]["solve_seconds"], "Frozen pre-write timing")
        prefix = (frozen / "events.jsonl").read_bytes()
        require((folder / "events.jsonl").read_bytes().startswith(prefix)
                and json.loads(prefix.splitlines()[-1]) == logs[i], "Frozen stage is not a prefix of final history")
        if last > cap and old["status"] == "iteration_cap":
            cost = old["solve_seconds_including_final_checkpoint"] - old["checkpoint_solve_seconds"]
            require(math.isfinite(cost) and cost >= 0 and cap in resumes, "Stage I/O timing correction")
            corrected_io += cost
        earlier[cap] = i
    if partial:
        selected = sorted({i for i in (0, 300, max(selected), *earlier.values()) if i in archived})
    metrics, max_error, prefix_error = {}, 0.0, None
    endpoint_fields = ("iterations", "step", "feasibility", "objective_difference", "targets_met", "checkpoint_sha256")
    for i in selected:
        metrics = inspect_snapshot(archived[i], logs[i], row, problem, zero_hash, i == selected[-1], caps)
        for cap, endpoint in earlier.items():
            if i == endpoint:
                info[f"stage_{cap}"] = {key: metrics[key] for key in endpoint_fields}
        max_error = max(max_error, metrics["original_transition_max_abs_error"])
        if i == 300:
            prefix_error = metrics["prefix_endpoint_max_abs_error"]
    info.update(metrics, archived_transitions_checked=len(selected), resume_events=len(resumes),
                resume_iterations=resumes,
                budget_resume_events=len(resumes) - len(extra_resumes), interruption_resume_events=len(extra_resumes),
                interruption_checkpoints=incidents, interruption_checkpoint_io_seconds=recovered_io,
                unmeasured_failure_recovery_overhead=bool(incidents),
                max_archived_transition_abs_error=max_error, logged_checkpoints=len(logs),
                prefix_endpoint_max_abs_error=prefix_error,
                prefix_replayed_from_zero=300 if 300 in selected else 0)
    if not terminal:
        return dict(info, status="in_progress", ordinary_ppa_seconds=None)
    expected_status = "converged" if metrics["targets_met"] else "iteration_cap"
    require(r["status"] == expected_status and r["problem_id"] == pid and r["iterations"] == last
            and (metrics["targets_met"] or last == caps[-1]) and r["iteration_cap"] == next(c for c in caps if last <= c)
            and r["runner_sha256"] == AUDITED_RUNNER_SHA and r["solution_route"] == ROUTE,
            "Invalid final outcome")
    for key in ("step", "feasibility", "objective_difference", "checkpoint_solve_seconds"):
        numbers_match(r[key], metrics[key], "Result file endpoint: " + key)
    elapsed = r["solve_seconds_including_final_checkpoint"]
    require(math.isfinite(elapsed) and elapsed >= metrics["checkpoint_solve_seconds"], "Timing endpoint")
    info[f"stage_{caps[-1]}"] = {key: metrics[key] for key in endpoint_fields}
    info["stage_endpoints"] = [dict(guard=c, **info[f"stage_{c}"]) for c in caps]
    return dict(info, status="met" if metrics["targets_met"] else "guard_unmet",
                raw_solver_seconds=elapsed, prior_stage_final_checkpoint_write_seconds=corrected_io,
                ordinary_ppa_seconds=elapsed + corrected_io + recovered_io)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Snapshot a running study; inspect zero, 300 and the last immutable archived state")
    parser.add_argument("--output", type=Path, help="Choose another verification-report path")
    args = parser.parse_args()
    rows = reference_rows()
    manifest_hash = sha(RUN / "manifest.json")
    manifest, jobs = verify_manifest(rows)
    caps, stages = prior_stages(rows, manifest["iteration_cap"])
    switches = historical_switch_rows(rows)
    records = []
    for pid in sorted(rows, key=lambda x: int(rows[x]["solve_id"])):
        try:
            records.append(verify_problem(rows[pid], jobs[pid], switches[pid], args.allow_partial, caps, stages))
        except Exception as exc:
            raise ValueError(f"Problem {pid}, historical solve {rows[pid]['solve_id']}: {exc}") from exc
    counts = {k: sum(r["status"] == k for r in records)
              for k in ("met", "guard_unmet", "in_progress", "not_started")}
    terminal = counts["met"] + counts["guard_unmet"] == 19
    audited = [r for r in records if r.get("archived_transitions_checked") is not None]
    def max_recorded(key):
        return max((r[key] for r in audited if r.get(key) is not None), default=None)
    validation_summary = dict(archived_states=sum(r["archived_transitions_checked"] for r in audited),
                              zero_prefixes=sum(r["prefix_replayed_from_zero"] == 300 for r in audited),
                              max_zero_prefix_state_absolute_error=max_recorded("prefix_endpoint_max_abs_error"),
                              max_archived_single_step_absolute_error=max_recorded("max_archived_transition_abs_error"),
                              old_switch_scalars_matched=sum(r["switch_scalar_max_abs_difference"] is not None for r in audited),
                              max_old_switch_scalar_absolute_difference=max_recorded("switch_scalar_max_abs_difference"),
                              resume_events=sum(r["resume_events"] for r in audited),
                              budget_resume_events=sum(r["budget_resume_events"] for r in audited),
                              interruption_resume_events=sum(r["interruption_resume_events"] for r in audited),
                              additional_incident_states=sum(len(r["interruption_checkpoints"]) for r in audited))
    if not args.allow_partial:
        require(terminal, "Missing terminal solves")
        failure_path = RUN / "failures.jsonl"
        failures = [json.loads(line) for line in failure_path.read_bytes().splitlines()] if failure_path.is_file() else []
        accounted = Counter(r["problem_id"] for r in records for _ in r["interruption_checkpoints"])
        require(Counter(f["problem_id"] for f in failures) == accounted
                and all("PermissionError" in f["error"] for f in failures), "Unaccounted worker failure")
        summary = read_json(RUN / "run_summary.json")
        require(summary["tasks"] == len(summary["results"]) == 19 and summary["converged"] == counts["met"],
                "Aggregate count and independently recomputed terminal states differ")
        summary_records = {r["problem_id"]: r for r in summary["results"]}
        require(summary_records.keys() == rows.keys(), "Aggregate problem identity")
        for record in records:
            r = summary_records[record["problem_id"]]
            require(r["status"] in ({"converged", "already_converged"} if record["targets_met"] else {"iteration_cap"})
                    and r["iterations"] == record["iterations"], "Aggregate problem outcome")
    require(sha(RUN / "manifest.json") == manifest_hash, "Run budget changed during verification; rerun the audit")
    report = dict(scope="19 repeat fits of previously LP-assisted problems among the 149 historical solves",
                  complete=terminal, full_archive_audit=not args.allow_partial, counts=counts,
                  validation_summary=validation_summary,
                  source_audit_sha256=ORIGINAL_AUDIT_SHA256, audited_runner_sha256=AUDITED_RUNNER_SHA,
                  verification_source_sha256=sha(Path(__file__)),
                  historical_switch_scalars_sha256=HISTORICAL_SWITCH_SHA256,
                  manifest_sha256=manifest_hash, iteration_cap=caps[-1],
                  budgets=caps, frozen_prior_manifest_sha256={str(k): sha(d / "manifest.json") for k, d in stages.items()},
                  rule="step < 0.0005, feasibility < 0.0005, normalised primal-dual difference <= 0.001",
                  ordinary_ppa_seconds="Recorded ordinary trajectory time including final checkpoint I/O, restored earlier stage-end writes, and the measured write interval of a checkpoint recovered after a status I/O error. Unmetered failure handling, queue time, validation and state reload are excluded.",
                  verification_scope="Historical input bindings; zero-state replays through iteration 300; source review; hash-linked checkpoint and restart records; full-operator transitions and diagnostics at audited archives. Unsaved interior transitions are not individually replayed.",
                  records=records)
    default_name = "independent_verification_partial.json" if args.allow_partial else "independent_verification.json"
    path = args.output or RUN / default_name
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, path)
    print(json.dumps({"complete": terminal, "full_archive_audit": not args.allow_partial, "counts": counts,
                      "report": str(path)}))


if __name__ == "__main__":
    main()
