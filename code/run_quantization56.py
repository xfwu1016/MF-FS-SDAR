"""Protocol-frozen estimator and quadratic-product rounding experiments."""
from pathlib import Path
import hashlib
import json
import math
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.datasets import load_svmlight_file
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import run_experiments as experiment
import run_revision22 as previous

OUT=ROOT/'results/quantization56'
PROTOCOL=json.loads((ROOT/'code/protocol56.json').read_text(encoding='utf-8'))
ROWS=[]
DIAGNOSTICS=[]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def dtrace(A,C,lam):
    bound=float(np.linalg.norm(A,2)*np.linalg.norm(C,2))
    target=A-C
    D=np.zeros_like(A)
    Y=D.copy()
    momentum=1.
    start=time.perf_counter()
    for iteration in range(1,200001):
        new=experiment.soft(Y-(experiment.op_L(Y,A,C)-target)/bound,lam/bound)
        updated=(1+math.sqrt(1+4*momentum**2))/2
        Y=new+(momentum-1)/updated*(new-D)
        D,momentum=new,updated
        if iteration%20==0:
            mapping=bound*(D-experiment.soft(D-(experiment.op_L(D,A,C)-target)/bound,lam/bound))
            residual=float(np.linalg.norm(mapping)/max(1.,np.linalg.norm(target),np.linalg.norm(D)))
            if residual<=1e-10:
                break
    return (D+D.T)/2,dict(seconds=time.perf_counter()-start,iterations=iteration,
                         normalized_mapping=residual,attained=residual<=1e-10,
                         feasibility_excess=max(0.,float(np.max(abs(experiment.op_L(D,A,C)-target)))-lam))


def dantzig_reference(A,C,lam):
    p=len(A)
    upper=np.triu_indices(p)
    weights=np.where(upper[0]==upper[1],1.,2.)
    columns=[]
    for i,j in zip(*upper):
        unit=np.zeros((p,p))
        unit[i,j]=unit[j,i]=1.
        columns.append(experiment.op_L(unit,A,C)[upper])
    matrix=np.array(columns).T
    constraints=np.block([[matrix,-matrix],[-matrix,matrix]])
    target=(A-C)[upper]
    rhs=np.r_[target+lam,-target+lam]
    costs=np.tile(weights,2)
    start=time.perf_counter()
    result=linprog(costs,A_ub=constraints,b_ub=rhs,bounds=(0,None),method='highs',
                   options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    seconds=time.perf_counter()-start
    if not result.success:
        raise RuntimeError(result.message)
    D=np.zeros_like(A)
    D[upper]=result.x[:len(weights)]-result.x[len(weights):]
    D[(upper[1],upper[0])]=D[upper]
    dual=float(rhs@result.ineqlin.marginals)
    mass=float(abs(D).sum())
    excess=max(0.,float(np.max(abs(experiment.op_L(D,A,C)-(A-C))))-lam)
    relative_gap=abs(mass-dual)/max(1.,mass,abs(dual))
    assert excess<=1e-7 and relative_gap<=1e-7,(excess,relative_gap)
    return D,dict(seconds=seconds,iterations=int(result.nit),feasibility_excess=excess,
                  relative_primal_dual_gap=relative_gap,dual_objective=dual,attained=True)


def evaluate(group,case,method,D,X,y,score,threshold,c=None,replicate=None,truth=None):
    upper=np.triu_indices(len(D))
    weights=np.where(upper[0]==upper[1],1.,2.)*D[upper]
    products=X[:,upper[0]]*X[:,upper[1]]
    quadratic=products@weights
    full_prediction=score<=threshold
    mass=float(abs(D).sum())
    assert np.isclose(mass,abs(weights).sum(),rtol=1e-12,atol=1e-12)
    for bits in PROTOCOL['rounding']['fractional_bits']:
        step=2.**(-bits)
        rounded=np.rint(products/step)*step
        error=(rounded-products)@weights
        bound=step*mass/2
        assert np.max(abs(error))<=bound+1e-10*max(1.,mass)
        certified=abs(score-threshold)>bound+1e-12
        prediction=(score+error)<=threshold
        assert np.all(prediction[certified]==full_prediction[certified])
        # Independent bounded-error envelope reaches this value for either sign.
        adversarial=(step/2)*np.sign(weights)
        assert np.isclose(adversarial@weights,bound,rtol=1e-12,atol=1e-12)
        ROWS.append(dict(group=group,case=case,method=method,c=c,replicate=replicate,bits=bits,
            mass=mass,bound=bound,score_mae=float(np.mean(abs(error))),
            score_rmse=float(np.sqrt(np.mean(error**2))),score_max_error=float(np.max(abs(error))),
            flip_rate=float(np.mean(prediction!=full_prediction)),
            balanced_accuracy=float(balanced_accuracy_score(y,prediction)),
            full_balanced_accuracy=float(balanced_accuracy_score(y,full_prediction)),
            certified_fraction=float(np.mean(certified)),threshold=float(threshold),
            relative_recovery=float(np.linalg.norm(D-truth)/np.linalg.norm(truth)) if truth is not None else None,
            test_n=len(y)))
    return quadratic


def simulations():
    specification=PROTOCOL['simulation']
    p=specification['p']
    for replicate,seed in enumerate(specification['replication_seeds']):
        model=experiment.make_cov_only_model(p,seed)
        train=experiment.sample_data(40,40,model,seed+1000)
        validation=experiment.sample_data(500,500,model,seed+2000)
        test=experiment.sample_data(1000,1000,model,seed+3000)
        scale=np.std(np.vstack(train),axis=0)
        A,C=[np.cov(x/scale,rowvar=False,bias=True) for x in train]
        V=np.vstack(validation)/scale
        X=np.vstack(test)/scale
        yv=np.repeat([0,1],500)
        y=np.repeat([0,1],1000)
        truth=scale[:,None]*model[4]*scale[None,:]
        arrays=dict(A=A,C=C,V=V,X=X,yv=yv,y=y,scale=scale,truth=truth)
        for c in specification['tuning_multipliers']:
            lam=c*math.sqrt(math.log(p)/40)
            case=f'sim_{replicate:02}_c{c:g}'
            for method,solver in [('Dantzig reference',dantzig_reference),('D-trace reference',dtrace)]:
                D,diag=solver(A,C,lam)
                DIAGNOSTICS.append(dict(group='simulation',case=case,method=method,lambda_value=lam,**diag))
                assert diag['attained'],(case,method,diag)
                scorev=np.einsum('bi,ij,bj->b',V,D,V)
                _,threshold=experiment.tune_threshold_low(scorev,yv)
                score=np.einsum('bi,ij,bj->b',X,D,X)
                evaluate('simulation',case,method,D,X,y,score,threshold,c,replicate,truth)
                tag='DS' if method.startswith('Dantzig') else 'DT'
                arrays[f'{tag}_c{c:g}']=D
                arrays[f'{tag}_threshold_c{c:g}']=np.array(threshold)
        np.savez_compressed(OUT/f'simulation_{replicate:02}.npz',**arrays)
        pd.DataFrame(ROWS).to_csv(OUT/'metrics.csv',index=False,float_format='%.17g')
        pd.DataFrame(DIAGNOSTICS).to_csv(OUT/'solver_diagnostics.csv',index=False,float_format='%.17g')
        print(f'Simulation replication {replicate+1}/20 complete.',flush=True)


def historical():
    with np.load(ROOT/'results/estimator_budget38/fits.npz',allow_pickle=False) as saved:
        for replicate in range(5):
            seed=previous.SEED+replicate
            model=experiment.make_cov_only_model(40,seed)
            V=np.vstack(experiment.sample_data(500,500,model,seed+20000))
            X=np.vstack(experiment.sample_data(1000,1000,model,seed+30000))
            for tag,method in [('LP','Dantzig reference'),('DT_feasible','D-trace reference')]:
                D=saved[f'rep{replicate}_{tag}']
                _,threshold=experiment.tune_threshold_low(np.einsum('bi,ij,bj->b',V,D,V),np.repeat([0,1],500))
                score=np.einsum('bi,ij,bj->b',X,D,X)
                evaluate('historical_matched',f'history_{replicate}',method,D,X,np.repeat([0,1],1000),
                         score,threshold,2.,replicate,model[4])


def leukemia():
    train,labels=load_svmlight_file(str(ROOT/'data/leu.bz2'),n_features=7129)
    test,testlabels=load_svmlight_file(str(ROOT/'data/leu.t.bz2'),n_features=7129)
    ytrain=(labels>0).astype(int)
    y=(testlabels>0).astype(int)
    _,X,columns=previous.preprocess(train.toarray(),ytrain,test.toarray())
    reference=pd.read_csv(ROOT/'results/leukemia_test_predictions.csv')
    threshold=-2*math.log(sum(ytrain==0)/sum(ytrain==1))
    for stem,method,old_name in [('mf','Archived PPA','MF-FS-SDAR'),('dtrace','Archived D-trace','D-trace')]:
        with np.load(ROOT/f'results/leukemia_{stem}_fit.npz',allow_pickle=False) as z:
            fit={key:z[key] for key in z.files}
        assert np.array_equal(columns,fit['selected_columns'])
        score=experiment.sdar_score(fit,X)
        old=reference[reference.method.eq(old_name)]
        assert np.allclose(threshold-score,old.score,rtol=1e-9,atol=1e-9)
        assert np.array_equal(score<=threshold,old.prediction.to_numpy())
        evaluate('leukemia','leukemia',method,fit['D'],X-fit['m1'],y,score,threshold)
    np.savez_compressed(OUT/'leukemia_inputs.npz',X=X,y=y,threshold=threshold)


def ai4i():
    raw=pd.read_csv(ROOT/'data/ai4i2020.csv')
    features,labels=experiment.engineer_ai4i(raw)
    ntr,nva=int(.70*len(features)),int(.15*len(features))
    scaler=StandardScaler().fit(features.iloc[:ntr].to_numpy(float))
    V=scaler.transform(features.iloc[ntr:ntr+nva].to_numpy(float))
    X=scaler.transform(features.iloc[ntr+nva:].to_numpy(float))
    yv=labels.iloc[ntr:ntr+nva].to_numpy(int)
    y=labels.iloc[ntr+nva:].to_numpy(int)
    with np.load(ROOT/'results/revision30_ai4i_real_fit.npz',allow_pickle=False) as z:
        fit={key:z[key] for key in ['D','beta','m1','m2','S1','S2','lamD']}
    meta=json.loads((ROOT/'results/ai4i_real_metadata.json').read_text(encoding='utf-8'))
    threshold=meta['selected_threshold']
    score=experiment.sdar_score(fit,X)
    assert np.isclose(balanced_accuracy_score(y,score<=threshold),.8831560758573795,atol=5e-4)
    evaluate('released_ai4i','released_ai4i','Archived PPA',fit['D'],X-fit['m1'],y,score,threshold)
    D,diag=dtrace(fit['S1'],fit['S2'],float(fit['lamD']))
    DIAGNOSTICS.append(dict(group='released_ai4i',case='released_ai4i',method='D-trace reference',
                            lambda_value=float(fit['lamD']),**diag))
    dt=dict(fit,D=D)
    _,dtthreshold=experiment.tune_threshold_low(experiment.sdar_score(dt,V),yv)
    evaluate('released_ai4i','released_ai4i','D-trace reference',D,X-fit['m1'],y,
             experiment.sdar_score(dt,X),dtthreshold)
    np.savez_compressed(OUT/'ai4i_inputs.npz',X=X,V=V,y=y,yv=yv,Dtrace=D,
                        Dtrace_threshold=dtthreshold,PPA_threshold=threshold)


def main():
    OUT.mkdir(exist_ok=False)
    started=time.perf_counter()
    with threadpool_limits(limits=1):
        simulations()
        historical()
        leukemia()
        ai4i()
    metrics=pd.DataFrame(ROWS)
    metrics.to_csv(OUT/'metrics.csv',index=False,float_format='%.17g')
    pd.DataFrame(DIAGNOSTICS).to_csv(OUT/'solver_diagnostics.csv',index=False,float_format='%.17g')
    fields=['mass','bound','score_mae','score_rmse','score_max_error','flip_rate',
            'balanced_accuracy','full_balanced_accuracy','certified_fraction','relative_recovery']
    means=metrics.groupby(['group','c','bits','method'],dropna=False)[fields].mean().reset_index()
    means.to_csv(OUT/'summary.csv',index=False,float_format='%.17g')
    pairs=[]
    sim=metrics[metrics.group.eq('simulation')]
    for (c,bits),group in sim.groupby(['c','bits']):
        ds=group[group.method.eq('Dantzig reference')].set_index('replicate')
        dt=group[group.method.eq('D-trace reference')].set_index('replicate')
        for field in fields:
            delta=ds[field]-dt[field]
            pairs.append(dict(c=c,bits=bits,metric=field,mean_DS_minus_DT=float(delta.mean()),
                              paired_SE=float(delta.std(ddof=1)/math.sqrt(len(delta))),replications=len(delta)))
    pd.DataFrame(pairs).to_csv(OUT/'paired_summary.csv',index=False,float_format='%.17g')
    input_names=['code/protocol56.json','code/run_quantization56.py',
        'results/estimator_budget38/fits.npz','results/leukemia_mf_fit.npz','results/leukemia_dtrace_fit.npz',
        'results/revision30_ai4i_real_fit.npz','data/ai4i2020.csv','data/leu.bz2','data/leu.t.bz2']
    report=dict(passed=True,protocol=PROTOCOL,elapsed_seconds=time.perf_counter()-started,
                input_sha256={name:sha(ROOT/name) for name in input_names},
                metric_rows=len(metrics),solver_fits=len(DIAGNOSTICS),
                max_simulation_feasibility=max(d['feasibility_excess'] for d in DIAGNOSTICS if d['group']=='simulation'),
                all_rounding_bounds_verified=True,all_certified_decisions_preserved=True,
                archived_leukemia_predictions_reproduced=True,
                scope='Software product-rounding emulation. Simulation Dantzig fits are LP references, separate from archived PPA classifiers.')
    (OUT/'run_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(means.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
