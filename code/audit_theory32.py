"""Independent finite checks accompanying the algebra in Section 4.

Run from any directory. Without --write it only prints the report. With
--write it records the report and its selected-state table under results/.
No fit or selection is rerun. Small constructed examples exercise the
identities, including cases in which their hypotheses fail.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def same(a, b, label, atol=2e-10, rtol=1e-11):
    require(np.allclose(a, b, atol=atol, rtol=rtol), label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linf(a):
    return float(np.max(np.abs(a)))


def inner(a, b):
    return float(np.vdot(a, b))


def op(a, b, x):
    return (a @ x @ b + b @ x @ a) * 0.5


def soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0)


def h_action(forward, adjoint, d, mu, eta):
    x, z, u = d
    return eta*x + adjoint(u), mu*z-u, forward(x)-z+2*u/mu


def selected_records(bindings):
    audit_path = RESULTS / "classification_step_audit.csv"
    bindings[audit_path.relative_to(ROOT).as_posix()] = sha(audit_path)
    with audit_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    output = []
    for study in ("digital_twin", "ai4i_real"):
        fit_path = RESULTS / f"revision30_{study}_fit.npz"
        meta_path = RESULTS / f"{study}_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        for path in (fit_path, meta_path):
            bindings[path.relative_to(ROOT).as_posix()] = sha(path)
        fit_id = int(meta["selected_audit_fit_id"])
        selected = [r for r in rows if int(r["fit_id"]) == fit_id]
        require(sorted(r["task"] for r in selected) == ["D", "beta"], "Selected tasks")
        with np.load(fit_path, allow_pickle=False) as fit:
            require(int(np.asarray(fit["audit_fit_id"]).item()) == fit_id, "Selected fit identity")
            for row in selected:
                path = (ROOT/row["checkpoint_path"]).resolve()
                require(path.is_relative_to(ROOT), "Checkpoint stays in release")
                digest = sha(path)
                require(digest == row["checkpoint_sha256"], "Checkpoint binding")
                bindings[path.relative_to(ROOT).as_posix()] = digest
                require(row["used_lp"].lower() == "false" and
                        row["converged_all_three"].lower() == "true", "Selected attained PPA fit")
                with np.load(path, allow_pickle=False) as state:
                    x, z, u = (state[k] for k in ("x", "z", "u"))
                    px, pz, pu = (state[k] for k in ("previous_x", "previous_z", "previous_u"))
                    a, b, s2 = (state[k] for k in ("A", "b", "S2"))
                    lam, mu, eta = (float(state[k].item()) for k in ("lam", "mu", "eta"))
                    same([lam, mu, eta], [float(row[k]) for k in ("lambda","mu","eta")], "PPA parameters")
                    task = row["task"]
                    require(np.array_equal(fit[task], x), "Selected coefficients equal endpoint")
                    if task == "D":
                        require(s2.size != 0, "Matrix task")
                        same(a, fit["S1"], "First matrix covariance")
                        same(s2, fit["S2"], "Second matrix covariance")
                        same(b, a-s2, "Matrix right hand side")
                        for q in (a, s2, x, z, u, px, pz, pu):
                            same(q, q.T, "Matrix symmetry")
                        forward = lambda y: op(a, s2, y)
                        adjoint = forward
                    else:
                        require(s2.size == 0, "Vector task")
                        same(a, fit["S2"], "Vector covariance")
                        same(b, fit["m2"]-fit["m1"], "Vector right hand side")
                        forward = lambda y: a @ y
                        adjoint = lambda y: a.T @ y
                    v = -u / max(1., linf(adjoint(u)))
                    dual_max = linf(adjoint(v))
                    require(dual_max <= 1 + 1e-12, "Scaled dual feasibility")
                    primal = float(np.abs(x).sum())
                    dual = -inner(v, b) - lam*float(np.abs(v).sum())
                    scale = max(1., primal, abs(dual))
                    signed = primal-dual
                    gamma = max(0., signed)
                    normalised = abs(signed)/scale
                    residual = forward(x)-z-b
                    eps = max(0., linf(forward(x)-b)-lam)
                    same([primal, dual, normalised, eps], [float(row[k]) for k in
                         ("l1_objective","dual_feasible_lower_bound","normalised_primal_dual_difference","feasibility")],
                         "Selected archived objectives and feasibility")
                    delta = (px-x, pz-z, pu-u)
                    hd = h_action(forward, adjoint, delta, mu, eta)
                    r2 = sum(inner(di, hi) for di, hi in zip(delta, hd))
                    require(r2 >= 0 and linf(z) <= lam + 1e-12, "Metric and projected z")
                    r = float(np.sqrt(r2))
                    same(hd[2], residual, "Multiplier identity", atol=3e-11)
                    feasibility_bound = float(np.sqrt(2/mu)*r)
                    require(eps <= linf(residual)+1e-11 and linf(residual) <= feasibility_bound+1e-10,
                            "Metric feasibility bound")
                    require(gamma <= scale*normalised + 1e-12, "Objective slack bound scale")
                    output.append(dict(study=study,fit_id=fit_id,solve_id=int(row["solve_id"]),task=task,
                        primal_l1=primal,dual_lower=dual,normalizer=scale,normalized_abs_difference=normalised,
                        signed_difference=signed,positive_dual_excess=gamma,feasibility=eps,h_step=r,
                        feasibility_from_h=feasibility_bound,dual_adjoint_max=dual_max,
                        multiplier_identity_max_error=linf(hd[2]-residual)))
    require([row["positive_dual_excess"] > 0 for row in output] == [True,True,False,False],
            "Observed signed-difference pattern on four canonical tasks")
    return output


def operator_examples():
    rng = np.random.default_rng(47132)
    p = 4
    a = np.diag([1.,2.,3.,5.])
    c = rng.normal(size=(p,p))
    b = np.eye(p)+c@c.T
    require(linf(a@b-b@a) > 1., "Noncommuting covariances")
    partitions = [[np.array([2,0]),np.array([3]),np.array([1])],
                  [np.array([3,1,0]),np.array([2])]]
    lmat = (np.kron(b,a)+np.kron(a,b))*0.5
    x = rng.normal(size=(p,p))
    u = rng.normal(size=(p,p))
    pack = lambda x: x.ravel(order="F")
    mu = .04
    eta = 1.1*mu*np.linalg.norm(lmat,2)**2
    def metric(l):
        ident = np.eye(l.shape[0])
        zero = np.zeros_like(ident)
        return np.block([[eta*ident,zero,l.T],[zero,mu*ident,-ident],[l,-ident,2*ident/mu]])
    h = metric(lmat)
    require(np.linalg.eigvalsh(h)[0] > 0, "Positive metric")
    same(pack(op(a,b,x)),lmat@pack(x),"Kronecker representation")
    max_adjoint_error = max_metric_error = max_trajectory_error = 0.
    for parts in partitions:
        q = np.eye(p*p)[:,np.concatenate([np.concatenate([np.arange(p*j,p*j+p) for j in js]) for js in parts])]
        same(q.T@q,np.eye(p*p),"Stacking isometry")
        same(q@np.concatenate([pack(x[:,js]) for js in parts]),pack(x),"Stacked reconstruction")
        ident = np.eye(p*p)
        z0 = np.zeros_like(ident)
        q3 = np.block([[q,z0,z0],[z0,ident,z0],[z0,z0,ident]])
        metric_error = linf(q3.T@h@q3-metric(lmat@q))
        require(metric_error<1e-11,"Metric conjugacy")
        max_metric_error=max(max_metric_error,metric_error)
        def localf(v, js):
            return .5*((a@v)@b[js,:]+(b@v)@a[js,:])
        def locala(w, js):
            return .5*(a@(w@b[:,js])+b@(w@a[:,js]))
        same(sum(localf(x[:,js],js) for js in parts),op(a,b,x),"Forward sum")
        for js in parts:
            e = abs(inner(localf(x[:,js],js),u)-inner(x[:,js],locala(u,js)))
            require(e < 1e-11,"Local adjoint")
            same(locala(u,js),op(a,b,u)[:,js],"Adjoint restriction")
            max_adjoint_error=max(max_adjoint_error,e)
        # Start with nonzero symmetric states. Compare each block-split update
        # against the independently evaluated full-matrix recurrence.
        v=(x+x.T)/2
        w=.01*(u+u.T)/2
        s=(u+u.T)/2
        blocks=[v[:,js].copy() for js in parts]
        sw,ss=w.copy(),s.copy()
        rhs=a-b
        for _ in range(12):
            nv=soft(v+op(a,b,s)/eta,1/eta)
            nw=np.clip(w-s/mu,-.2,.2)
            ns=s-.5*mu*(2*(op(a,b,nv)-nw-rhs)-(op(a,b,v)-w-rhs))
            new_blocks=[soft(vk+locala(ss,js)/eta,1/eta) for js,vk in zip(parts,blocks)]
            zw=np.clip(sw-ss/mu,-.2,.2)
            cur=sum(localf(vk,js) for js,vk in zip(parts,new_blocks))-zw-rhs
            prev=sum(localf(vk,js) for js,vk in zip(parts,blocks))-sw-rhs
            su=ss-.5*mu*(2*cur-prev)
            err=max([linf(nv[:,js]-vk) for js,vk in zip(parts,new_blocks)]+[linf(nw-zw),linf(ns-su)])
            require(err<1e-10,"Split/full trajectory")
            for value in (nv,nw,ns):
                same(value,value.T,"Symmetric trajectory")
            max_trajectory_error=max(max_trajectory_error,err)
            v,w,s,blocks,sw,ss=nv,nw,ns,new_blocks,zw,su
    # With L=0, x=0, z=0, u=1, lambda=2, the z update distinguishes mu.
    z_for_mu=[float(np.clip(-1/m,-2,2)) for m in (1.,2.)]
    same(z_for_mu,[-1.,-.5],"Unequal mu counterexample")
    # With L=I, x=(2,2), u=0, mu=1/2, the safe full eta=1
    # and a different safe eta=2 in the second block give distinct x updates.
    x_full = soft(np.array([2.,2.]),1.)
    x_unequal = soft(np.array([2.,2.]),np.array([1.,.5]))
    same(x_full,[1,1],"Scalar-metric reference")
    same(x_unequal,[1,1.5],"Unequal eta counterexample")
    return dict(partitions=[[js.tolist() for js in group] for group in partitions],
        steps_per_partition=12,commutator_max=linf(a@b-b@a),adjoint_pairing_max_error=max_adjoint_error,
        conjugated_metric_max_error=max_metric_error,trajectory_max_error=max_trajectory_error,
        unequal_mu_first_z=z_for_mu,unequal_eta_first_x=[x_full.tolist(),x_unequal.tolist()])


def perturbation_examples():
    # L=diag(1,0), S={1}: h2^2 <= 4 h1^2 on C2, so a=1/5.
    # Equality is attained at h=(1,2). The calculations check exact witnesses.
    a = np.diag([1.,0.])
    curvature=1/5
    edge=np.array([1.,2.])
    same(inner(edge,a@edge)/inner(edge,edge),curvature,"Attained curvature on C2")
    kappa,tau=3/curvature,3.
    cases=[]
    for h,xi in [(np.array([2.,3.]),1.),(np.array([1.,2.]),1.),(np.array([.25,2.]),2.)]:
        require(abs(h[1])<=abs(h[0])+xi,"Slacked cone")
        rhs=kappa*linf(a@h)+tau*xi
        require(np.linalg.norm(h)<=rhs,"Two-branch bound")
        cases.append(dict(h=h.tolist(),xi=xi,curvature_branch=bool(xi<=abs(h[0])),upper_bound=rhs))
    zero=np.array([.25,-.5])
    require(np.linalg.norm(zero)<=np.abs(zero).sum(),"Empty support: l2 <= xi")
    # A rank-one PSD matrix and two equally sparse feasible points with the
    # same objective demonstrate why a curvature or identifiability hypothesis matters.
    bad=np.ones((2,2))
    x0=np.array([1.,0.]); x=np.array([0.,1.]); rhs=bad@x0
    same(bad@x-rhs,[0,0],"Counterexample feasibility")
    same(np.abs(x).sum()-np.abs(x0).sum(),0.,"Counterexample objectives")
    hbad=x-x0
    same(inner(hbad,bad@hbad),0.,"Nonzero null direction on cone")
    # Scalar feasible truth x0=b=2, L=1, lambda=0, dual V=-1.
    # At x=1 an infeasible primal gives signed difference -1 and xi=0.
    signed=1.-2.
    same(max(0.,signed),0.,"One-sided objective slack at infeasible x")
    return dict(singular_curvature=curvature,kappa=kappa,tau=tau,slack_cases=cases,
                empty_support_l2=float(np.linalg.norm(zero)),empty_support_l1=float(np.abs(zero).sum()),
                nullspace_counterexample_norm_error=float(np.linalg.norm(hbad)),
                infeasible_scalar_signed_gap=signed)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    bindings={}
    with threadpool_limits(limits=1):
        selected=selected_records(bindings)
        matrix=operator_examples()
        perturbation=perturbation_examples()
    table=io.StringIO(newline="")
    writer=csv.DictWriter(table,fieldnames=list(selected[0]),lineterminator="\n")
    writer.writeheader(); writer.writerows(selected)
    contents=table.getvalue().encode("utf-8")
    report=dict(passed=True,scope="Constructed finite checks and recomputation from four existing selected PPA endpoints. General results depend on the algebraic proofs in the manuscript.",
                new_training_runs=0,test_predictions_used=False,
                script_sha256=sha(Path(__file__)),input_sha256=bindings,selected=selected,
                operator_examples=matrix,perturbation_examples=perturbation,
                selected_csv_sha256=hashlib.sha256(contents).hexdigest())
    out=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if args.write:
        (RESULTS/"theory_diagnostics_revision32.csv").write_bytes(contents)
        (RESULTS/"theory_diagnostics_revision32.json").write_bytes(out.encode("utf-8"))
    else:
        print(out,end="")


if __name__=="__main__":
    main()
