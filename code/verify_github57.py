"""Read-only terminal-state verification; not a reconstruction of the full trajectory."""
from pathlib import Path
import hashlib,json,math,subprocess,sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    entries={line[66:]:line[:64] for line in (ROOT/'MANIFEST.sha256').read_text().splitlines()}
    for name,expected in entries.items():assert sha(ROOT/name)==expected,('file changed',name)
    audit=pd.read_csv(ROOT/'results/classification_step_audit.csv').drop_duplicates('solve_id')
    assert len(audit)==149 and not audit.used_lp.any()
    attained=0;largest_transition=0.
    for row in audit.itertuples():
        p=ROOT/row.checkpoint_path;assert sha(p)==row.checkpoint_sha256
        with np.load(p,allow_pickle=False) as d:
            A,b,S2=d['A'],d['b'],d['S2'];x,z,u=d['x'],d['z'],d['u']
            px,pz,pu=(d[k] for k in ['previous_x','previous_z','previous_u'])
            lam,mu,eta=(float(d[k]) for k in ['lam','mu','eta'])
            op=lambda v:.5*(A@v@S2+S2@v@A) if S2.size else A@v
            adj=lambda v:op(v) if S2.size else A.T@v
            dual=-u;dual=dual/max(1.,float(abs(adj(dual)).max()))
            pobj=float(abs(x).sum());dobj=-float((dual*b).sum())-lam*float(abs(dual).sum())
            feas=max(0.,float(abs(op(x)-b).max())-lam)
            gap=abs(pobj-dobj)/max(1.,abs(pobj),abs(dobj))
            step=math.sqrt(sum(float(((a-c)**2).sum()) for a,c in [(x,px),(z,pz),(u,pu)]))
            bound=float(np.linalg.norm(A,2))*(float(np.linalg.norm(S2,2)) if S2.size else 1.)
            assert eta>mu*bound**2
            v=px+adj(pu)/eta;xx=np.sign(v)*np.maximum(abs(v)-1/eta,0.)
            zz=np.clip(pz-pu/mu,-lam,lam)
            uu=pu-(mu/2)*(2*(op(xx)-zz-b)-(op(px)-pz-b))
            transition=max(float(abs(a-c).max()) for a,c in [(x,xx),(z,zz),(u,uu)])
            largest_transition=max(largest_transition,transition);assert transition<1e-8
            for actual,expected in [(step,row.step),(feas,row.feasibility),(gap,row.normalised_primal_dual_difference),
                                    (pobj,row.l1_objective),(dobj,row.dual_feasible_lower_bound)]:
                assert np.isclose(actual,expected,atol=1e-8,rtol=1e-9),(row.solve_id,actual,expected)
            passed=step<5e-4 and feas<5e-4 and gap<=1e-3
            assert passed==bool(row.converged_all_three)==bool(d['converged'])
            attained+=passed
    assert attained==140
    subprocess.run([sys.executable,str(ROOT/'code/run_revision30_classification.py'),'--check-inputs'],check=True)
    for name in ['quantization56/independent_audit.json','input_rounding57/checks.json']:
        assert json.loads((ROOT/'results'/name).read_text())['passed']
    print(json.dumps(dict(passed=True,manifest_files=len(entries),unique_PPA_problems=149,attained=140,
        budget_limited=9,all_safe_steps=True,max_terminal_transition_error=largest_transition,
        scope='Independent terminal diagnostics and final update; original trajectory-audit reports are retained provenance, not rerun from omitted snapshots.'),indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
