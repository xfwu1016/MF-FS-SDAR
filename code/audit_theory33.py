"""Check numerical terms in Propositions 2 and 3 from frozen PPA endpoints.

Default: print the report. With --write: save the report and three CSVs in
results/. No solver, model-selection procedure or prediction is run. SHA-256
verification of the simulated training draws requires the archived numerical
environment. The ground truth comes from the exact generating functions.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GENERATOR = "results/classification_run_sources/run_experiments.py"
FROZEN = {
    "results/classification_step_audit.csv": "d9f8862dafebfa89b48a0da81828c4866d8060ea25bae95f979ba2cddd61e011",
    "results/pure_ppa30/manifest.json": "ef841c77e11db9fe529a5a2e59ce6c20d5875e439ec23b85c6d202104217e886",
    "results/revision31_validation_sensitivity.csv": "16e3b6e466326e02bcba1fc5c60e82884e5a64f542183d822f1310a526b6411c",
    "results/theory_diagnostics_revision32.csv": "566bbca0a610f70b7999534a917d344d655eefdb493f919f53719d8178f45e5b",
    "results/theory_diagnostics_revision32.json": "74ff13d23358ffa5ec594be4997e44086dbe24ae41ee4f88f3c653074be0703d",
    GENERATOR: "3d82433cd12e235f0a693aaa8a4883c49fc950b8f77fc478822803bde534678d",
    "results/digital_twin_metadata.json": "d9a56b97878a5b8abec45f8cb43a6921268025390e853b3d53df9a0c16809fff",
    "results/ai4i_real_metadata.json": "ceab3f829b78f37b7eb2f2ad82128e78f66718f172c5b4bd25ff5ebdb2a28240",
    "results/revision30_digital_twin_fit.npz": "21c4bfe7efb0eae9aaea6a52ee4f97dc329125fac7948d7b55edee4fbf2aecb1",
    "results/revision30_ai4i_real_fit.npz": "7c22e4bebaf299f6ce7c30564393f96e5389ee43ff0bcd44b3df6f862968baf5",
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def same(left, right, label, atol=2e-9):
    require(np.allclose(left, right, rtol=1e-11, atol=atol), label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bind(relative, expected, bindings):
    path = (ROOT / relative).resolve()
    require(path.is_relative_to(ROOT), "Input outside package")
    digest = sha(path.read_bytes())
    require(digest == expected, "Frozen input hash mismatch: " + relative)
    bindings[relative] = digest
    return path


def read_rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def linf(x):
    return float(np.max(np.abs(x)))


def l1(x):
    return float(np.abs(x).sum())


def inner(x, y):
    return float(np.vdot(x, y))


def linear_operator(task, state):
    first, second = state["A"], state["S2"]
    if task == "D":
        return lambda y: (first @ y @ second + second @ y @ first) / 2
    return lambda y: first @ y


def operator_statistics(task, state):
    a = state["A"]
    if task == "D":
        c = state["S2"]
        d = np.outer(a.diagonal(), c.diagonal())
        return float(((d+d.T)/2).max()), float(np.linalg.eigvalsh(a)[0]*np.linalg.eigvalsh(c)[0])
    return float(a.diagonal().max()), float(np.linalg.eigvalsh(a)[0])


def generator_functions():
    # Use only three pure data functions from the SHA-verified archive.
    # Importing its module would initialise result directories and classifiers.
    path = ROOT / GENERATOR
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    names = {"make_model", "make_cov_only_model", "sample_data"}
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    require({f.name for f in tree.body} == names, "Generator definitions")
    namespace = {"np": np, "eigvalsh": np.linalg.eigvalsh}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


def recreate_training(row, generators):
    stage = row["stage"]
    design, dimension, replicate = stage.split("/")
    p, rep = int(dimension[1:]), int(replicate[3:])
    general = design == "simulation_general"
    require(general or design == "simulation_covariance_only", "Unknown design")
    n = 150 if general else 400
    generator = "make_model" if general else "make_cov_only_model"
    model_seed = (1000 if general else 8000) + 10*p + rep
    training_seed = (2000 if general else 9000) + rep
    require([int(row[k]) for k in ("n_class0", "n_class1", "p")] == [n,n,p], "Simulation shape")
    model = generators[generator](p, model_seed)
    x1, x2 = generators["sample_data"](n, n, model, training_seed)
    digest = sha(np.ascontiguousarray(x1).tobytes()+np.ascontiguousarray(x2).tobytes()
                 +str((x1.shape,x2.shape)).encode())
    require(digest == row["data_sha256"], "Regenerated training draws differ: " + stage)
    moments = (np.cov(x1, rowvar=False, bias=True), np.cov(x2, rowvar=False, bias=True),
               x2.mean(0)-x1.mean(0))
    provenance = dict(stage=stage, generator=generator, model_seed=model_seed, training_seed=training_seed,
                      n_per_class=n, p=p, training_sha256=digest)
    return model[-2:], moments, provenance


def simulation_record(row, state, endpoint, v, spectral_floor, simulation):
    truth_pair, moments, provenance = simulation
    task = row["task"]
    op = linear_operator(task, state)
    s1, s2, mean_difference = moments
    if task == "D":
        same(state["A"],s1,"Simulation first covariance")
        same(state["S2"],s2,"Simulation second covariance")
        same(state["b"],s1-s2,"Simulation matrix target")
    else:
        same(state["A"],s2,"Simulation vector covariance")
        same(state["b"],mean_difference,"Simulation mean target")
    require(provenance["training_sha256"] == row["data_sha256"], "Simulation source identity")
    x0 = truth_pair[0 if task == "D" else 1]
    x, z, u, b = (state[k] for k in ("x","z","u","b"))
    lam, eps, B = (endpoint[k] for k in ("lambda","eps","B"))
    residual0 = op(x0)-b
    z0 = np.clip(residual0, -lam, lam)
    e0 = residual0-z0
    rho = linf(residual0)
    delta0 = linf(e0)
    same(delta0,max(0.,rho-lam),"Clipped reference mismatch")
    xi = max(0., l1(x)-l1(x0))
    corrected_gamma = max(0., l1(x)-endpoint["dual_lower"]+delta0*l1(v))
    error = float(np.linalg.norm(x-x0))
    s = int(np.count_nonzero(x0))
    require(spectral_floor>0, "Positive sample spectrum on Monte Carlo studies")
    if s:
        kappa = 2/spectral_floor
        tau = 1+kappa*np.sqrt(s)*B
        bound = float(kappa*np.sqrt(s)*(2*lam+eps+delta0)+tau*corrected_gamma)
    else:
        bound = corrected_gamma
    require(xi <= corrected_gamma+2e-10 and error <= bound+2e-10, "Reference bound")
    # Fundamental VI with bar z=clip(Lx0-b).  The multiplier term is -<u,e0>.
    dx, dz, du = (state["previous_"+k]-state[k] for k in ("x","z","u"))
    mu, eta = (float(state[k].item()) for k in ("mu","eta"))
    h1, h2, h3 = eta*dx+op(du), mu*dz-du, op(dx)-dz+2*du/mu
    vi_rhs = inner(x-x0,h1)+inner(z-z0,h2)+inner(u,h3)-inner(u,e0)
    require(l1(x)-l1(x0) <= vi_rhs+2e-8, "Projected-reference fundamental VI")
    record = dict(solve_id=endpoint["solve_id"], stage=row["stage"], task=task,
                  model_seed=provenance["model_seed"], training_seed=provenance["training_seed"],
                  data_sha256=provenance["training_sha256"], true_s=s)
    record.update({"lambda":lam}, truth_residual=rho, truth_residual_over_lambda=rho/lam,
                  delta0=delta0, delta0_over_lambda=delta0/lam, truth_feasible=bool(rho<=lam),
                  true_l1=l1(x0), parameter_error=error, observed_objective_excess=xi,
                  dual_l1=l1(v), corrected_gamma=corrected_gamma, global_curvature_floor=spectral_floor,
                  robust_bound=bound,bound_over_error=(bound/error if error else ""),
                  projected_comparator_vi_upper=vi_rhs)
    return record


def witness_record(prior, endpoint, row, unique_rows):
    study, task = prior["study"], prior["task"]
    fit_id, sid = int(prior["fit_id"]), int(prior["solve_id"])
    canonical = next(r for r in read_rows("classification_step_audit.csv")
                     if int(r["fit_id"]) == fit_id and r["task"] == task)
    require(int(canonical["solve_id"]) == sid, "Selected fit-to-solve mapping")
    with (RESULTS / (study+"_metadata.json")).open(encoding="utf-8-sig") as stream:
        require(int(json.load(stream)["selected_audit_fit_id"])==fit_id, "Selected fit metadata")
    candidates = [r for r in unique_rows if r["data_sha256"] == row["data_sha256"] and r["task"] == task
                  and float(r["lambda"]) < float(row["lambda"])]
    witness = max(candidates,key=lambda r: float(r["lambda"]))
    with (np.load(ROOT/row["checkpoint_path"],allow_pickle=False) as state,
          np.load(ROOT/witness["checkpoint_path"],allow_pickle=False) as other,
          np.load(RESULTS/("revision30_"+study+"_fit.npz"),allow_pickle=False) as fit):
        for key in ("A","b","S2"):
            require(np.array_equal(state[key],other[key]), "Witness operator/target mismatch")
        x,w,u,b = state["x"],other["x"],state["u"],state["b"]
        require(np.array_equal(x,fit[task]),"Selected coefficients equal returned model")
        same([endpoint["eps"],endpoint["gamma"],endpoint["dual_lower"]],
             [float(prior[k]) for k in ("feasibility","positive_dual_excess","dual_lower")],"R32 selected diagnostics")
        op = linear_operator(task,state)
        lam = endpoint["lambda"]
        rho_w = linf(op(w)-b)
        eps = endpoint["eps"]
        require(rho_w < lam and eps > 0,"Strict witness feasibility and positive selected excess")
        theta0 = eps/(eps+lam-rho_w)
        theta = theta0+(1.-theta0)*1e-8
        feasible = x+theta*(w-x)
        primal_residual = linf(op(feasible)-b)
        v = -(1-1e-10)*u/max(1.,linf(op(u)))
        dual_norm = linf(op(v))
        upper, lower = l1(feasible), -inner(v,b)-lam*l1(v)
        require(primal_residual < lam and dual_norm < 1 and upper >= lower,"Empirical objective bracket")
        record = dict(study=study, fit_id=fit_id, solve_id=sid, task=task,
                      witness_solve_id=int(witness["solve_id"]),
                      witness_attained_own_three_targets=witness["converged_all_three"]=="True")
        record.update({"lambda":lam},witness_lambda=float(witness["lambda"]),selected_residual=lam+eps,
                      witness_residual=rho_w,theta_min_sufficient=theta0,theta=theta,
                      mix_residual=primal_residual,primal_margin=lam-primal_residual,
                      dual_adjoint_max=dual_norm,dual_margin=1-dual_norm,
                      dual_lower=lower,primal_upper=upper,relative_width=(upper-lower)/max(1.,upper,abs(lower)),
                      selected_to_witness_mix_distance=float(np.linalg.norm(feasible-x)),
                      q=endpoint["q"],eps_over_lambda=eps/lam,
                      gamma_over_primal=endpoint["gamma"]/endpoint["primal_l1"],
                      gamma_over_lambda=endpoint["gamma"]/lam, H_bound_over_eps=float(prior["feasibility_from_h"])/eps)
        return record


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode("utf-8")


def limits(rows, key):
    values = [r[key] for r in rows]
    return [min(values),max(values)]


def audit():
    bindings = {}
    for path,digest in FROZEN.items():
        bind(path,digest,bindings)
    rows = read_rows("classification_step_audit.csv")
    unique = {}
    for r in rows:
        k = int(r["solve_id"])
        if k in unique:
            for key in ("data_sha256","task","lambda","checkpoint_path","checkpoint_sha256","converged_all_three","used_lp"):
                require(r[key]==unique[k][key],"Identical-solve cache binding")
        else:
            unique[k] = r
    require(set(unique)==set(range(149)), "Unique canonical solve identifiers")
    generators, simulations, endpoints, truths = generator_functions(), {}, [], []
    for sid,row in sorted(unique.items()):
        path = bind(row["checkpoint_path"],row["checkpoint_sha256"],bindings)
        require(row["used_lp"]=="False","Canonical solve uses pure PPA")
        with np.load(path,allow_pickle=False) as state:
            task,stage = row["task"],row["stage"]
            x,u,b = (state[k] for k in ("x","u","b"))
            op = linear_operator(task,state)
            lam = float(state["lam"].item())
            same(lam,float(row["lambda"]),"Tuning level")
            B, floor = operator_statistics(task,state)
            v = -u/max(1.,linf(op(u)))
            require(linf(op(v))<=1+1e-11,"Reconstructed dual scaling")
            P,ell = l1(x),-inner(v,b)-lam*l1(v)
            gamma = max(0.,P-ell)
            eps = max(0.,linf(op(x)-b)-lam)
            scale = max(1.,P,abs(ell))
            same([P,ell,eps,abs(P-ell)/scale],
                 [float(row[k]) for k in ("l1_objective","dual_feasible_lower_bound","feasibility",
                                          "normalised_primal_dual_difference")],"Frozen numerical diagnostics")
            endpoint = dict(solve_id=sid,stage=stage,task=task,converged_all_three=row["converged_all_three"]=="True",
                            checkpoint_path=row["checkpoint_path"],checkpoint_sha256=row["checkpoint_sha256"])
            endpoint.update({"lambda":lam}, eps=eps,primal_l1=P,dual_lower=ell,gamma=gamma,B=B,
                            eps_over_lambda=eps/lam,gamma_over_lambda=gamma/lam,
                            gamma_over_primal=(gamma/P if P else ""),q=eps/(2*lam)+3*B*gamma/(4*lam))
            endpoints.append(endpoint)
            if stage.startswith("simulation_"):
                if stage not in simulations:
                    simulations[stage] = recreate_training(row,generators)
                truths.append(simulation_record(row,state,endpoint,v,floor,simulations[stage]))
    selected = [witness_record(prior,endpoints[int(prior["solve_id"])],unique[int(prior["solve_id"])],unique.values())
                for prior in read_rows("theory_diagnostics_revision32.csv")]
    groups = {}
    for design in ("simulation_general","simulation_covariance_only"):
        for task in ("D","beta"):
            group = [r for r in truths if r["stage"].startswith(design+"/") and r["task"]==task]
            nonzero = [r for r in group if r["parameter_error"]]
            groups[design+"/"+task] = dict(count=len(group), true_feasible=sum(r["truth_feasible"] for r in group),
                truth_residual_over_lambda=limits(group,"truth_residual_over_lambda"),
                actual_parameter_error=limits(group,"parameter_error"),robust_bound=limits(group,"robust_bound"),
                bound_over_nonzero_error=(limits(nonzero,"bound_over_error") if nonzero else None))
    spectra = {}
    for study in ("digital_twin","ai4i_real"):
        with np.load(RESULTS/("revision30_"+study+"_fit.npz"),allow_pickle=False) as fit:
            spectra[study]={}
            for key in ("S1","S2"):
                a=fit[key]
                eig=np.linalg.eigvalsh(a)
                spectra[study][key]=dict(p=a.shape[0],numerical_rank=int(np.linalg.matrix_rank(a)),
                                          min_eigenvalue=float(eig[0]),max_eigenvalue=float(eig[-1]))
    counts = dict(endpoint_rows=len(endpoints), attained=sum(r["converged_all_three"] for r in endpoints),
                  training_draws_verified=len(simulations),simulation_truth_rows=len(truths),
                  true_feasible=sum(r["truth_feasible"] for r in truths), selected_witness_rows=len(selected))
    require(list(counts.values())==[149,140,60,120,24,4], "Archive counts")
    tables = {"theory_endpoints_revision33.csv":csv_bytes(endpoints),
              "theory_simulation_truth_revision33.csv":csv_bytes(truths),
              "theory_selected_witnesses_revision33.csv":csv_bytes(selected)}
    report = dict(passed=True,counts=counts,new_training_runs=0,new_lp_runs=0,new_predictions=0,
                  script_sha256=sha(Path(__file__).read_bytes()),input_sha256=bindings,
                  csv_sha256={name:sha(data) for name,data in tables.items()},
                  q_definition="eps/(2*lambda) + 3*B*gamma/(4*lambda), B=max diag(L). For nonempty true support and C1 curvature, bounds the ratio of the endpoint terms to the leading 2*kappa*sqrt(s)*lambda term in the parameter-error bound. Comparator mismatch terms are separate. q is an arithmetic diagnostic only for empty support; it does not measure observed estimation or prediction error.",
                  simulation_policy="Original generator and training seeds. Fixed tuning levels and training-sample SHA-256 checked against the frozen solve records. Parameter error uses Frobenius or Euclidean norm. Each bound uses the sample spectral floor and the corrected comparator slack (P-ell+delta0*||v||_1)_+. For s=0 use the direct bound.",
                  simulation_seed_bindings=[simulations[k][2] for k in sorted(simulations)],
                  simulation_groups=groups,application_spectra=spectra,
                  witness_policy={"reference":"Same data, task, operator and RHS; nearest strictly smaller archived tuning level. Directly check its feasibility for the selected lambda.",
                    "mix":"theta0=eps/(eps+lambda-rho_w), theta=theta0+(1-theta0)*1e-8; xF=x+theta*(w-x).",
                    "dual":"v=-(1-1e-10)*u/max(1,||L*u||_inf). L is self-adjoint.",
                    "checks":"Evaluate ||LxF-b||_inf < lambda and ||L*v||_inf < 1. Bounds use finite-precision arithmetic.",
                    "objective":"lower=-<v,b>-lambda*||v||_1, upper=||xF||_1, relative width=(upper-lower)/max(1,upper,abs(lower)).",
                    "usage":"Post hoc witnesses for the empirical optimal objective only. All returned PPA fits, selection, predictions and stopping targets use their original endpoints."})
    return report,tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        report,tables=audit()
    payload=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if args.write:
        for name,data in tables.items():
            (RESULTS/name).write_bytes(data)
        (RESULTS/"theory_diagnostics_revision33.json").write_bytes(payload.encode("utf-8"))
    else:
        print(payload,end="")


if __name__=="__main__":
    main()
