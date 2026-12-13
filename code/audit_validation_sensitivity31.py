"""Post-hoc selection sensitivity using existing validation-grid rows only.

This script never fits a model, invokes a numerical solver, or opens test
predictions/results.  It executes only the original selection statements
extracted from run_experiments.py, first on the complete stored grid and then
on its currently numerically attained subset.  The primary protocol and all
existing inputs remain unchanged.
"""
from pathlib import Path
import ast
import csv
import hashlib
import json
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def target_name(node):
    return node.targets[0].id if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) else None


def source_rules(source_path):
    text = source_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(text)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    synthetic = functions["run_digital_twin"]
    outer = next(node for node in synthetic.body if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "cD")
    inner = next(node for node in outer.body if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "cB")
    update = next(node for node in inner.body if isinstance(node, ast.If) and any(target_name(item) == "best" for item in node.body))
    require(ast.unparse(update.test) == "best is None or val > best[0]", "Original synthetic selection comparison changed")
    require(len(update.body) == 1 and not update.orelse, "Unexpected original synthetic selection statement")
    original_tuple = update.body[0].value
    require(isinstance(original_tuple, ast.Tuple) and [ast.unparse(v) for v in original_tuple.elts] == ["val", "cD", "cB", "th", "fit"], "Original synthetic winner assignment changed")
    real = functions["run_real_ai4i_application"]
    assignments = {target_name(node): node for node in real.body if target_name(node)}
    names = ["best_val", "positive_resolution", "eligible", "selected"]
    positions = [real.body.index(assignments[name]) for name in names]
    require(positions == list(range(positions[0], positions[0]+4)), "Original released selection statements are no longer consecutive")
    real_nodes = [assignments[name] for name in names]
    return {
        "digital_twin": dict(cD=ast.literal_eval(outer.iter), cB=ast.literal_eval(inner.iter),
                             nodes=[update], text=ast.unparse(update)),
        "ai4i_real": dict(cD=ast.literal_eval(assignments["cD_grid"].value), cB=ast.literal_eval(assignments["cB_grid"].value),
                          nodes=real_nodes, text="\n".join(ast.unparse(node) for node in real_nodes)),
    }


class ValidationPositiveCount:
    """Supply only the recorded validation positive count to the original rule."""
    def __init__(self, count):
        self.count = int(count)

    def sum(self):
        return self.count


def choose(rows, label, rule, positive_count):
    # AST statements are copied unchanged from the original protocol.  Calling
    # the original application functions would also refit/evaluate models and
    # is deliberately avoided here.
    compiled = compile(ast.Module(body=rule["nodes"], type_ignores=[]), "original_selection_statements", "exec")
    if label == "digital_twin":
        namespace = {"__builtins__": {}, "best": None}
        for row in rows:
            namespace.update(val=row["validation_balanced_accuracy"], cD=row["cD"], cB=row["cB"], th=row["threshold"], fit=row)
            exec(compiled, namespace, namespace)
        winner = namespace["best"][-1]
        best = max(row["validation_balanced_accuracy"] for row in rows)
        band = 0.0
        eligible = [row for row in rows if row["validation_balanced_accuracy"] == best]
    else:
        namespace = {"__builtins__": {"max": max, "int": int}, "grid_rows": rows,
                     "yva": ValidationPositiveCount(positive_count)}
        exec(compiled, namespace, namespace)
        winner, best, band, eligible = (namespace[key] for key in ("selected", "best_val", "positive_resolution", "eligible"))
    return winner, float(best), float(band), eligible


def main():
    source = ROOT / "code/run_experiments.py"
    rules = source_rules(source)
    audit_path = RESULTS / "classification_step_audit.csv"
    audit = pd.read_csv(audit_path)
    require(len(audit) == 360 and audit.solve_id.nunique() == 149, "Unexpected primary audit denominator")
    require(not audit.used_lp.any(), "A current audit row used LP")
    met = (audit.step < audit.stopping_tolerance) & (audit.feasibility < audit.stopping_tolerance) & (audit.normalised_primal_dual_difference <= audit.objective_tolerance)
    require((met == audit.converged_all_three).all(), "Audit attainment labels differ from the original numerical criteria")
    require(audit.stopping_tolerance.eq(5e-4).all() and audit.objective_tolerance.eq(1e-3).all(), "Original numerical thresholds changed")
    summaries, studies = [], {}
    inputs = [source, audit_path]
    for label in ("digital_twin", "ai4i_real"):
        grid_path, meta_path = RESULTS/f"{label}_tuning_grid.csv", RESULTS/f"{label}_metadata.json"
        inputs.extend([grid_path, meta_path])
        grid = pd.read_csv(grid_path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        actual_pairs = list(zip(grid.cD, grid.cB))
        expected_pairs = [(float(d), float(b)) for d in rules[label]["cD"] for b in rules[label]["cB"]]
        require(actual_pairs == expected_pairs and len(set(actual_pairs)) == len(grid), "Grid rows differ from the original enumeration/tie order: "+label)
        subset = audit[audit.stage.str.startswith(label+"/grid/")]
        binding = {}
        for fit_id, rows in subset.groupby("fit_id", sort=False):
            require(len(rows) == 2 and set(rows.task) == {"D", "beta"} and rows.cD.nunique() == rows.cB.nunique() == 1, "Ambiguous candidate/task binding")
            pair = (float(rows.cD.iloc[0]), float(rows.cB.iloc[0]))
            require(pair not in binding, "Duplicate candidate fit ID")
            binding[pair] = dict(candidate_fit_id=int(fit_id), all_three_met=bool(rows.converged_all_three.all()),
                                 task_solve_ids={row.task: int(row.solve_id) for row in rows.itertuples()})
        require(set(binding) == set(actual_pairs), "Grid/audit candidate set mismatch")
        rows = []
        for index, row in enumerate(grid.to_dict("records")):
            require(all(math.isfinite(float(row[key])) for key in ("cD", "cB", "validation_balanced_accuracy", "threshold")), "Nonfinite existing validation value")
            row = {key: float(row[key]) for key in ("cD", "cB", "validation_balanced_accuracy", "threshold")}
            row.update(grid_row=index, **binding[(row["cD"], row["cB"])])
            rows.append(row)
        positive_count = int(metadata["validation_counts"][1])
        primary_id = int(metadata["selected_audit_fit_id"])
        primary_pair = (float(metadata["selected_cD"]), float(metadata["selected_cB"]))
        primary_tasks = audit[audit.fit_id.eq(primary_id)]
        require(len(primary_tasks) == 2 and primary_tasks.converged_all_three.all(), "A primary selected task is unmet")
        require(set(primary_tasks.solve_id) == set(binding[primary_pair]["task_solve_ids"].values()), "Selected refit and candidate do not reuse the same numerical problems")
        outcomes = {}
        for scope, candidates in (("full_grid_primary", rows), ("attained_subset_posthoc", [row for row in rows if row["all_three_met"]])):
            winner, best, band, eligible = choose(candidates, label, rules[label], positive_count)
            same_pair = (winner["cD"], winner["cB"]) == primary_pair
            if scope == "full_grid_primary":
                require(same_pair, "The original full-grid rule does not reproduce the published primary selection")
            best_row = next(row for row in candidates if row["validation_balanced_accuracy"] == best)
            summary = dict(study=label, scope=scope, full_grid_candidates=len(rows), candidates_considered=len(candidates),
                attained_candidates=sum(row["all_three_met"] for row in candidates), unmet_candidates=sum(not row["all_three_met"] for row in candidates),
                validation_positive_count=positive_count, validation_max=best, validation_band=band, eligibility_cutoff=best-band,
                eligible_validation_max=max(row["validation_balanced_accuracy"] for row in eligible),
                eligible_candidates=len(eligible), eligible_attained=sum(row["all_three_met"] for row in eligible), eligible_unmet=sum(not row["all_three_met"] for row in eligible),
                first_maximiser_cD=best_row["cD"], first_maximiser_cB=best_row["cB"], first_maximiser_fit_id=best_row["candidate_fit_id"], first_maximiser_attained=best_row["all_three_met"],
                selected_cD=winner["cD"], selected_cB=winner["cB"], selected_candidate_fit_id=winner["candidate_fit_id"], primary_selected_fit_id=primary_id,
                selected_validation_balanced_accuracy=winner["validation_balanced_accuracy"], selected_threshold=winner["threshold"], selected_attained=winner["all_three_met"],
                same_pair_as_primary=same_pair)
            summaries.append(summary)
            outcomes[scope] = summary
        if "selected" in grid:
            marked = grid[grid.selected]
            require(len(marked) == 1 and tuple(marked[["cD", "cB"]].iloc[0]) == primary_pair, "Stored selected grid label differs")
        studies[label] = dict(grid_order_preserved=True, original_selection_ast=rules[label]["text"],
            primary_selection_reproduced=True, primary_numerical_task_ids={row.task: int(row.solve_id) for row in primary_tasks.itertuples()},
            selection_unchanged_on_current_attained_subset=outcomes["attained_subset_posthoc"]["same_pair_as_primary"],
            distinct_unmet_problem_ids=sorted(set(int(row.solve_id) for row in subset[~subset.converged_all_three].itertuples())), summaries=outcomes)
    report = dict(passed=True, diagnostic="post-hoc validation-only selection sensitivity of the existing finite-budget grid",
        primary_protocol_changed=False, existing_result_or_metadata_files_changed=False, model_fits_or_solver_calls=0,
        test_predictions_or_test_scores_read=False, new_test_scores_computed=False,
        interpretation="This post-hoc check applies the original selection rules to currently attained candidates only and records whether the selected pair changes. It does not recover the exact-optimisation validation scores of the nine unresolved numerical problems or establish selection invariance after their further convergence.",
        source_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        diagnostic_script_sha256=digest(Path(__file__)), studies=studies, table=summaries)
    json_path, csv_path = RESULTS/"revision31_validation_sensitivity.json", RESULTS/"revision31_validation_sensitivity.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(json.dumps(dict(passed=True, rows=len(summaries), studies={key: value["selection_unchanged_on_current_attained_subset"] for key,value in studies.items()}, json=json_path.as_posix(), csv=csv_path.as_posix()), indent=2))


if __name__ == "__main__":
    main()
