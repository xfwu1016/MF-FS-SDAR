"""Frozen-coefficient input-rounding sensitivity check; no training or retuning."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import run_experiments as ex
import run_revision22 as previous
OLD=ROOT/'results/quantization56';OUT=ROOT/'results/input_rounding57'

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def cases():
    old=pd.read_csv(OLD/'metrics.csv')
    for rep in range(20):
        z=np.load(OLD/f'simulation_{rep:02}.npz')
        for c in [.5,1,2]:
            for tag,method in [('DS','Dantzig reference'),('DT','D-trace reference')]:
                yield 'simulation',f'sim_{rep:02}_c{c:g}',method,c,rep,z['X'],z['y'],z[f'{tag}_c{c:g}'],np.zeros(20),np.zeros(20),float(z[f'{tag}_threshold_c{c:g}']),None
    saved=np.load(ROOT/'results/estimator_budget38/fits.npz')
    for rep in range(5):
        seed=previous.SEED+rep;model=ex.make_cov_only_model(40,seed)
        X=np.vstack(ex.sample_data(1000,1000,model,seed+30000))
        for tag,method in [('LP','Dantzig reference'),('DT_feasible','D-trace reference')]:
            threshold=old[(old.case==f'history_{rep}')&(old.method==method)].iloc[0].threshold
            yield 'historical_matched',f'history_{rep}',method,2,rep,X,np.repeat([0,1],1000),saved[f'rep{rep}_{tag}'],np.zeros(40),np.zeros(40),threshold,None
    z=np.load(OLD/'leukemia_inputs.npz')
    for stem,method in [('mf','Archived PPA'),('dtrace','Archived D-trace')]:
        fit=dict(np.load(ROOT/f'results/leukemia_{stem}_fit.npz'))
        yield 'leukemia','leukemia',method,None,None,z['X'],z['y'],fit['D'],fit['m1'],fit['beta'],float(z['threshold']),fit
    z=np.load(OLD/'ai4i_inputs.npz');fit=dict(np.load(ROOT/'results/revision30_ai4i_real_fit.npz'))
    for D,method,t in [(fit['D'],'Archived PPA',z['PPA_threshold']),(z['Dtrace'],'D-trace reference',z['Dtrace_threshold'])]:
        updated=dict(fit,D=D)
        yield 'released_ai4i','released_ai4i',method,None,None,z['X'],z['y'],D,fit['m1'],fit['beta'],float(t),updated

def main():
    OUT.mkdir(exist_ok=False);rows=[];inputs={'code/protocol57.json','code/run_input_rounding57.py'}
    inputs.update(p.relative_to(ROOT).as_posix() for p in OLD.glob('*.npz'))
    inputs.update(['results/estimator_budget38/fits.npz','results/leukemia_mf_fit.npz','results/leukemia_dtrace_fit.npz','results/revision30_ai4i_real_fit.npz','results/quantization56/metrics.csv','results/quantization56/audited_summary.csv'])
    with threadpool_limits(limits=1):
        for group,case,method,c,rep,X,y,D,m1,beta,t,fit in cases():
            D=(D+D.T)/2;w=X-m1
            score=ex.sdar_score(fit,X) if fit is not None else np.einsum('ni,ij,nj->n',X,D,X)
            full=score<=t;mass=abs(D).sum();betamass=abs(beta).sum()
            for bits in [2,4,6,8]:
                delta=2.**(-bits);eps=delta/2;rounded=np.rint(X/delta)*delta;h=rounded-X
                newscore=ex.sdar_score(fit,rounded) if fit is not None else np.einsum('ni,ij,nj->n',rounded,D,rounded)
                difference=newscore-score
                expansion=2*np.einsum('ni,ij,nj->n',w,D,h)+np.einsum('ni,ij,nj->n',h,D,h)-2*h@beta
                assert np.allclose(difference,expansion,atol=1e-8,rtol=1e-8)
                # Reverse expansion around rounded features makes this guard observable.
                B=mass*(2*np.max(abs(rounded-m1),axis=1)*eps+eps**2)+2*betamass*eps
                assert np.all(abs(difference)<=B+1e-8)
                pred=newscore<=t;accepted=abs(newscore-t)>B+1e-12
                assert np.all(pred[accepted]==full[accepted])
                hybrid=pred.copy();hybrid[~accepted]=full[~accepted];assert np.array_equal(hybrid,full)
                rows.append(dict(group=group,case=case,method=method,c=c,replicate=rep,bits=bits,
                    score_mae=float(np.mean(abs(difference))),flip_rate=float(np.mean(pred!=full)),
                    balanced_accuracy=float(balanced_accuracy_score(y,pred)),full_balanced_accuracy=float(balanced_accuracy_score(y,full)),
                    observed_guard_acceptance=float(np.mean(accepted)),mean_bound=float(np.mean(B)),test_n=len(y)))
    result=pd.DataFrame(rows);assert len(result)==536
    result.to_csv(OUT/'metrics.csv',index=False,float_format='%.17g')
    fields=['score_mae','flip_rate','balanced_accuracy','full_balanced_accuracy','observed_guard_acceptance','mean_bound']
    summary=result.groupby(['group','c','bits','method'],dropna=False)[fields].mean().reset_index()
    summary.to_csv(OUT/'summary.csv',index=False,float_format='%.17g')
    old=pd.read_csv(OLD/'audited_summary.csv');precision=[]
    for key,g in old.groupby(['group','c','method'],dropna=False):
        reached=g[g.observable_certified_fraction>=.99].sort_values('bits')
        precision.append(dict(group=key[0],c=key[1],method=key[2],first_tested_bits_at_99_percent_mean_acceptance=int(reached.iloc[0].bits) if len(reached) else '>8'))
    pd.DataFrame(precision).to_csv(OUT/'descriptive_product_precision.csv',index=False)
    report=dict(passed=True,rows=536,all_score_differences_independently_expanded=True,all_bounds_valid=True,
                all_certified_decisions_match_full_precision=True,input_sha256={n:sha(ROOT/n) for n in sorted(inputs)},
                scope='Post-revision input-rounding sensitivity check and descriptive coverage summary; not a hardware test or precision selection rule.')
    (OUT/'checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(summary[summary.bits.eq(2)].to_string(index=False));print(pd.DataFrame(precision).to_string(index=False))
if __name__=='__main__':main()
