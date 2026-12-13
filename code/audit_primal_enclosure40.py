"""Exactly feasible objective enclosures for the five unchanged R39 factor endpoints.

The witness uses binary64 Woodbury solves only to propose a point. Exact
factor contractions verify its strict feasibility. Rational convex mixing
and the independently certified rational dual give actual optimum intervals.
No PPA iterate, stopping status, prediction or recorded runtime is replaced.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse, hashlib, json
import numpy as np
from threadpoolctl import threadpool_limits
from audit_factor_accuracy39 import Dyadic, ExactFactor

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def inverse_factor(f,a):
    return np.eye(len(f))/a - (f @ np.linalg.solve(np.eye(f.shape[1])+f.T@f/a,f.T))/(a*a)

def rational_matrix(a):
    return np.array([F(float(v)) for v in a.flat],dtype=object).reshape(a.shape)

def build(witness):
    directory=ROOT/'results/factor_accuracy39'
    old=json.loads((directory/'summary.json').read_text(encoding='utf-8'))
    with np.load(directory/'snapshots.npz',allow_pickle=False) as saved:
        f,g=saved['F'],saved['G']
        a,c,lam=(float(saved[k]) for k in ('alpha','gamma','lam'))
        op=ExactFactor(f,g,a,c); b=Dyadic.array(saved['b'])
        assert witness.shape==(100,100) and np.array_equal(witness,witness.T)
        w=Dyadic.array(witness)
        rho_w=(op.action(w)-b).norm_inf()
        assert rho_w<F(lam), 'Proposed witness did not pass exact strict feasibility'
        rows=[]
        for prior in old['rows']:
            n=prior['step_number']; x=Dyadic.array(saved['D_'+str(n)])
            u=Dyadic.array(saved['U_'+str(n)])
            rho=(op.action(x)-b).norm_inf()
            scale=max(F(1),op.action(u).norm_inf())
            lower=((u*b).total()-F(lam)*u.norm_l1())/scale
            assert lower==F(prior['certified_lower_exact'])
            theta=max(F(0),(rho-F(lam))/(rho-rho_w)) if rho>F(lam) else F(0)
            assert 0<=theta<1
            # Fractions are used here independently of dyadic denominator alignment.
            xx=rational_matrix(saved['D_'+str(n)]); ww=rational_matrix(witness)
            repaired=(1-theta)*xx+theta*ww
            upper=sum(abs(v) for v in repaired.flat)
            perturb=max(abs(v) for v in (repaired-xx).flat)
            residual_bound=(1-theta)*rho+theta*rho_w
            assert residual_bound<=F(lam) and upper>=lower
            # Direct substitution of the mixed exact images, not only the norm bound.
            ex=op.action(x); ew=op.action(w)
            exact_residual=max(abs((1-theta)*F(int(v),ex.d)+theta*F(int(z),ew.d)-F(int(bb),b.d))
                for v,z,bb in zip(ex.n.flat,ew.n.flat,b.n.flat))
            assert exact_residual<=F(lam)
            nonnegative_lower=max(F(0),lower)
            width=(upper-nonnegative_lower)/max(F(1),upper)
            rows.append(dict(iteration=n,endpoint_objective_exact=str(x.norm_l1()),
                endpoint_positive_violation_exact=str(max(F(0),rho-F(lam))),
                mixture_weight_exact=str(theta),feasible_residual_inf_exact=str(exact_residual),
                feasible_upper_exact=str(upper),dual_lower_exact=str(lower),
                nonnegative_dual_lower_exact=str(nonnegative_lower),
                normalized_interval_width_exact=str(width),maximum_entry_change_exact=str(perturb),
                exact_primal_feasible=True,exact_dual_feasible=True,
                endpoint_unchanged=True))
        return dict(revision=40,passed=True,
            source_sha256=sha(Path(__file__)),snapshot_sha256=sha(directory/'snapshots.npz'),
            inherited_summary_sha256=sha(directory/'summary.json'),
            witness_method='Binary64 Woodbury inverse difference from factors, explicitly symmetrized and then checked by exact factor action against the independent stored B.',
            witness_sha256=hashlib.sha256(np.ascontiguousarray(witness,dtype='<f8').tobytes()).hexdigest(),
            witness_file_sha256=sha(ROOT/'results/primal_enclosure40/witness.npz'),
            witness_residual_inf_exact=str(rho_w),lambda_exact=str(F(lam)),
            witness_mass_exact=str(w.norm_l1()),rows=rows,
            scope='Exact feasible rational comparison points, distinct from unchanged PPA endpoints. Genuine objective intervals follow weak duality. No statistical, runtime, new generic duality, or PPA convergence claim.')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--generate',action='store_true')
    args=parser.parse_args();path=ROOT/'results/primal_enclosure40/summary.json'
    with threadpool_limits(limits=1):
        witness_path=path.parent/'witness.npz'
        if args.generate:
            path.parent.mkdir(exist_ok=True)
            with np.load(ROOT/'results/factor_accuracy39/snapshots.npz',allow_pickle=False) as saved:
                witness=inverse_factor(saved['G'],float(saved['gamma']))-inverse_factor(saved['F'],float(saved['alpha']))
                witness=(witness+witness.T)/2
                np.savez_compressed(witness_path,V=witness)
        with np.load(witness_path,allow_pickle=False) as stored:result=build(stored['V'])
    if args.generate:
        path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    else:assert json.loads(path.read_text(encoding='utf-8'))==result
    for r in result['rows']:
        print(r['iteration'],'objective interval',float(F(r['dual_lower_exact'])),float(F(r['feasible_upper_exact'])),
              'relative width',float(F(r['normalized_interval_width_exact'])),flush=True)

if __name__=='__main__':main()
