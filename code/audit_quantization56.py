"""Independent full-matrix product-rounding audit and observable decision certificate."""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import run_experiments as ex
import run_revision22 as prev
OUT=ROOT/'results/quantization56'

def run():
    original=pd.read_csv(OUT/'metrics.csv')
    rows=[]
    def check(group,case,method,D,X,y,score,threshold):
        selected=original[(original.group==group)&(original.case==case)&(original.method==method)]
        assert len(selected)==4
        products=X[:,:,None]*X[:,None,:]
        quadratic=np.einsum('nij,ij->n',products,D)
        assert np.allclose(products,products.transpose(0,2,1))
        full=score<=threshold
        for _,r in selected.iterrows():
            delta=2.**(-int(r.bits))
            error=np.einsum('nij,ij->n',np.rint(products/delta)*delta,D)-quadratic
            rounded=score+error
            pred=rounded<=threshold
            B=delta*abs(D).sum()/2
            accepted=abs(rounded-threshold)>B+1e-12
            assert np.all(pred[accepted]==full[accepted])
            fallback=pred.copy();fallback[~accepted]=full[~accepted]
            assert np.array_equal(fallback,full)
            values=dict(mass=abs(D).sum(),bound=B,score_mae=np.mean(abs(error)),
                score_rmse=np.sqrt(np.mean(error**2)),score_max_error=np.max(abs(error)),
                flip_rate=np.mean(pred!=full),balanced_accuracy=balanced_accuracy_score(y,pred),
                full_balanced_accuracy=balanced_accuracy_score(y,full),
                certified_fraction=np.mean(abs(score-threshold)>B+1e-12))
            for key,value in values.items():
                assert np.isclose(r[key],value,atol=2e-10,rtol=2e-10),(case,key,r[key],value)
            assert max(abs(error))<=B+1e-9
            row=r.to_dict()
            row.update(observable_certified_fraction=float(np.mean(accepted)),
                       fallback_fraction=float(np.mean(~accepted)),
                       hybrid_flip_rate=float(np.mean(fallback!=full)))
            rows.append(row)
    for rep in range(20):
        z=np.load(OUT/f'simulation_{rep:02}.npz')
        for c in [.5,1.,2.]:
            for tag,method in [('DS','Dantzig reference'),('DT','D-trace reference')]:
                D=z[f'{tag}_c{c:g}'];X=z['X']
                check('simulation',f'sim_{rep:02}_c{c:g}',method,D,X,z['y'],
                      np.einsum('ni,ij,nj->n',X,D,X),float(z[f'{tag}_threshold_c{c:g}']))
    z=np.load(ROOT/'results/estimator_budget38/fits.npz')
    for rep in range(5):
        seed=prev.SEED+rep;model=ex.make_cov_only_model(40,seed)
        X=np.vstack(ex.sample_data(1000,1000,model,seed+30000))
        for tag,method in [('LP','Dantzig reference'),('DT_feasible','D-trace reference')]:
            D=z[f'rep{rep}_{tag}']
            row=original[(original.case==f'history_{rep}')&(original.method==method)].iloc[0]
            check('historical_matched',f'history_{rep}',method,D,X,np.repeat([0,1],1000),
                  np.einsum('ni,ij,nj->n',X,D,X),row.threshold)
    inp=np.load(OUT/'leukemia_inputs.npz')
    for stem,method in [('mf','Archived PPA'),('dtrace','Archived D-trace')]:
        z=np.load(ROOT/f'results/leukemia_{stem}_fit.npz');fit=dict(z)
        check('leukemia','leukemia',method,fit['D'],inp['X']-fit['m1'],inp['y'],
              ex.sdar_score(fit,inp['X']),float(inp['threshold']))
    inp=np.load(OUT/'ai4i_inputs.npz');fit=dict(np.load(ROOT/'results/revision30_ai4i_real_fit.npz'))
    for D,method,t in [(fit['D'],'Archived PPA',inp['PPA_threshold']),
                        (inp['Dtrace'],'D-trace reference',inp['Dtrace_threshold'])]:
        updated=dict(fit,D=D)
        if method=='Archived PPA':
            archived=pd.read_csv(ROOT/'results/classification_test_predictions.csv.gz')
            archived=archived[(archived.stage=='ai4i_real')&(archived.method=='MF-FS-SDAR')]
            current=ex.sdar_score(updated,inp['X'])
            assert np.array_equal(current<=float(t),archived.y_pred.to_numpy())
            assert np.allclose(-current,archived.score_positive,rtol=1e-9,atol=1e-9)
        check('released_ai4i','released_ai4i',method,D,inp['X']-fit['m1'],inp['y'],
              ex.sdar_score(updated,inp['X']),float(t))
    audited=pd.DataFrame(rows)
    assert len(audited)==len(original)==536
    audited.to_csv(OUT/'audited_metrics.csv',index=False,float_format='%.17g')
    fields=['mass','bound','score_mae','score_rmse','score_max_error','flip_rate','balanced_accuracy',
            'full_balanced_accuracy','relative_recovery','observable_certified_fraction','fallback_fraction','hybrid_flip_rate']
    summary=audited.groupby(['group','c','bits','method'],dropna=False)[fields].mean().reset_index()
    summary.to_csv(OUT/'audited_summary.csv',index=False,float_format='%.17g')
    pairs=[]
    for (c,bits),g in audited[audited.group=='simulation'].groupby(['c','bits']):
        ds=g[g.method=='Dantzig reference'].set_index('replicate')
        dt=g[g.method=='D-trace reference'].set_index('replicate')
        for field in fields:
            diff=ds[field]-dt[field]
            pairs.append(dict(c=c,bits=bits,metric=field,mean_difference=diff.mean(),
                              paired_SE=diff.std(ddof=1)/math.sqrt(20),replications=20))
    pd.DataFrame(pairs).to_csv(OUT/'audited_pairs.csv',index=False,float_format='%.17g')
    report=dict(passed=True,rows_checked=len(rows),independent_full_matrix_recalculation=True,
                observable_certificate_valid_all_cases=True,hybrid_decisions_equal_full_precision_all_cases=True,
                numerical_equality_tolerance=2e-10,
                scope='Rounding only of quadratic products; no claim about coefficient quantization, clipping or accumulation error.')
    (OUT/'independent_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(summary[['group','c','bits','method','observable_certified_fraction']].to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
