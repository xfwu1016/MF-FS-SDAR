"""Evaluate the original classification protocol using pure-PPA endpoints only.

The19 zero-start long runs are produced separately. The130 already accepted
pure-PPA endpoints are reused. No iterative solver or LP is called here.
"""
from pathlib import Path
import argparse,hashlib,json,platform,shutil,time,sys
import numpy as np,pandas as pd
import scipy,sklearn,matplotlib,threadpoolctl
from threadpoolctl import threadpool_limits,threadpool_info
import run_experiments as e

ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results';H=R/'history_revision29'
CALLS=[];INDEX={};PROBLEMS=[]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def key(A,b,S2,lam,mu,eta):
    h=hashlib.sha256()
    for x in [A,b,S2]:
        q=np.ascontiguousarray(x);h.update(str(q.shape).encode());h.update(q.tobytes())
    # Parameters are matched separately within a small float-serialization tolerance.
    return h.hexdigest()

def freeze_history():
    H.mkdir(exist_ok=True)
    names=['classification_step_audit.csv','classification_environment.json','classification_test_predictions.csv.gz',
        'classification_audit_summary.csv','classification_solver_attribution.csv',
        'digital_twin_results.csv','digital_twin_metadata.json','digital_twin_tuning_grid.csv','digital_twin_D.npy',
        'ai4i_real_results.csv','ai4i_real_metadata.json','ai4i_real_tuning_grid.csv','ai4i_real_D.npy',
        'revision27_digital_twin_fit.npz','revision27_ai4i_real_fit.npz',
        'matrix_convergence.csv','vector_convergence.csv','ai4i_real_matrix_convergence.csv','ai4i_real_vector_convergence.csv']
    for name in names:
        if (R/name).exists() and not (H/name).exists():shutil.copy2(R/name,H/name)
    baseline=json.loads((H/'classification_environment.json').read_text(encoding='utf-8'))
    assert str(baseline['revision'])=='28'

def prepare_index():
    manifest=json.loads((R/'pure_ppa30/manifest.json').read_text(encoding='utf-8'))
    independent=json.loads((R/'pure_ppa30/independent_verification.json').read_text(encoding='utf-8'))
    assert independent['complete'] and independent['full_archive_audit']
    assert independent['manifest_sha256']==sha(R/'pure_ppa30/manifest.json'),'Final numerical stage is not independently verified'
    assert (R/'pure_ppa30/run_summary.json').exists(),'Numerical stage is still running'
    old=pd.read_csv(H/'classification_step_audit.csv').drop_duplicates('solve_id')
    audit=pd.read_csv(R/'pure_ppa30/audit.csv')
    by_id=audit.set_index('problem_id')
    assert len(audit)==19 and audit.iteration_cap.eq(int(manifest['iteration_cap'])).all()
    for row in old.itertuples():
        if row.solution_route=='pure_fixed_parameter_ppa':
            p=R/'continuation_states'/f'{row.checkpoint_id}.npz';origin='retained_revision28_pure_ppa'
        else:
            assert row.checkpoint_id in by_id.index
            p=R/'pure_ppa30'/row.checkpoint_id/'latest.npz';origin='new_revision30_zero_start_pure_ppa'
        with np.load(p,allow_pickle=False) as d:
            A=d['A'].copy();b=d['b'].copy();S2=d['S2'].copy()
            info=dict(path=p,problem_id=row.checkpoint_id,old_solve_id=int(row.solve_id),task=row.task,
                A=A,b=b,S2=S2,lam=float(d['lam']),mu=float(d['mu']),eta=float(d['eta']),origin=origin)
            if origin.startswith('new_'):info['audited_solve_seconds']=float(by_id.loc[row.checkpoint_id,'solve_seconds'])
        INDEX.setdefault(key(A,b,S2,info['lam'],info['mu'],info['eta']),[]).append(info)
        PROBLEMS.append(info)
    assert len(PROBLEMS)==149

def read_endpoint(A,b,S2,lam,mu,eta):
    candidates=INDEX.get(key(A,b,S2,lam,mu,eta),[])
    matches=[q for q in candidates if all(np.isclose(q[name],v,rtol=1e-12,atol=1e-14) for name,v in [('lam',lam),('mu',mu),('eta',eta)])]
    assert len(matches)==1,('Problem/parameter mismatch',len(matches),len(b),lam)
    info=matches[0];CALLS.append(info)
    with np.load(info['path'],allow_pickle=False) as d:
        x=d['x'].copy();u=d['u'].copy();history=d['history'].copy()
        if history.shape[1]==6:history=history[:,[0,1,2,4]]
        assert history.shape[1]==4
        return x,history.tolist(),float(d['eta']),u

def matrix(A,S2,b,lam,mu=1.,max_iter=1500,tol=5e-4,eta=None,return_state=False,objective_tol=None,**kwargs):
    assert eta is not None and tol==5e-4 and objective_tol==1e-3
    result=read_endpoint(A,b,S2,lam,mu,eta)
    return result if return_state else result[:3]
def vector(A,b,lam,mu=1.,max_iter=1500,tol=5e-4,eta=None,return_state=False,objective_tol=None,**kwargs):
    assert eta is not None and tol==5e-4 and objective_tol==1e-3
    result=read_endpoint(A,b,np.array([]),lam,mu,eta)
    return result if return_state else result[:3]

def save_fit(label,fit):
    keys={'D','beta','m1','m2','S1','S2','hD','hB','etaD','etaB','muD','muB','safe_LD','safe_LB','lamD','lamB','audit_fit_id'}
    values={k:np.asarray(v) for k,v in fit.items() if k in keys}
    np.savez_compressed(R/f'revision30_{label}_fit.npz',**values)
    # Compatibility alias used by the inherited numerical verification routines.
    shutil.copy2(R/f'revision30_{label}_fit.npz',R/f'revision27_{label}_fit.npz')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-inputs',action='store_true');args=parser.parse_args()
    freeze_history();prepare_index()
    if args.check_inputs:print('149 pure-PPA problem definitions matched;19 long-run inputs available.');return
    np.random.seed(0);e.matrix_ppa=matrix;e.vector_ppa=vector
    long_manifest=json.loads((R/'pure_ppa30/manifest.json').read_text(encoding='utf-8'))
    cap=int(long_manifest['iteration_cap'])
    e.CLASSIFICATION_MAX_ITER_OVERRIDE=cap;e.CLASSIFICATION_TOLERANCE_OVERRIDE=5e-4
    e.CLASSIFICATION_OBJECTIVE_TOLERANCE=1e-3;e.CLASSIFICATION_CACHE_ENABLED=True
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        pools=threadpool_info()
        e.run_simulations(True)
        print('Simulation predictions recomputed from unchanged pure-PPA states.',flush=True)
        e.CLASSIFICATION_CONTEXT='digital_twin';_,fit=e.run_digital_twin();save_fit('digital_twin',fit)
        print('Synthetic application grid/selection/predictions recomputed from pure PPA.',flush=True)
        e.CLASSIFICATION_CONTEXT='ai4i_real';_,fit,_=e.run_real_ai4i_application();save_fit('ai4i_real',fit)
        print('Released application grid/selection/predictions recomputed from pure PPA.',flush=True)
    pd.DataFrame(e.CLASSIFICATION_PREDICTION_ROWS).to_csv(R/'classification_test_predictions.csv.gz',index=False,compression='gzip')
    audit=pd.read_csv(R/'classification_step_audit.csv')
    assert len(audit)==360 and len(CALLS)==audit.solve_id.nunique()==149
    evidence={}
    for sid,info in enumerate(CALLS):
        p=info['path']
        with np.load(p,allow_pickle=False) as d:
            seconds=float(d['solve_seconds']);it=int(d['iterations'])
            if info['origin'].startswith('new_'):
                final=json.loads((p.parent/'result.json').read_text(encoding='utf-8'))
                assert int(final['iterations'])==it
                # The stage audit restores earlier cap-checkpoint write overhead
                # omitted by the immutable runner's raw resumed elapsed counter.
                seconds=info['audited_solve_seconds']
            evidence[sid]=dict(checkpoint_id=info['problem_id'],checkpoint_path=p.relative_to(ROOT).as_posix(),
                checkpoint_sha256=sha(p),solution_route='pure_fixed_parameter_ppa',endpoint_origin=info['origin'],
                unique_solve_seconds=seconds,ordinary_ppa_iterations=it,used_lp=False,
                active_lp_columns=0,refinement_seconds=0.,ppa_tail_iterations=0)
    for field in next(iter(evidence.values())):audit[field]=audit.solve_id.map(lambda n:evidence[int(n)][field])
    audit['seconds']=np.where(audit.reused_identical_subproblem,0.,audit.unique_solve_seconds)
    audit['reached_iteration_cap']=(~audit.converged_all_three)&audit.iterations.ge(audit.max_iter)
    audit.to_csv(R/'classification_step_audit.csv',index=False)
    app=audit[~audit.stage.str.startswith('simulation_')].drop_duplicates('solve_id')
    assert len(app)==29
    app.to_csv(R/'application_ppa30_audit.csv',index=False)
    for label in ['digital_twin','ai4i_real']:
        mp=R/f'{label}_metadata.json';meta=json.loads(mp.read_text(encoding='utf-8'))
        selected=audit[audit.fit_id==meta['selected_audit_fit_id']]
        table=pd.read_csv(R/f'{label}_results.csv')
        table.loc[table.method=='MF-FS-SDAR','training_seconds']=selected.unique_solve_seconds.sum()
        table.to_csv(R/f'{label}_results.csv',index=False)
        meta.update(numerical_revision='30',solution_route='pure PPA only',selected_all_three=bool(selected.converged_all_three.all()),
                    training_seconds_definition='Sum of recorded corrected PPA trajectory times for selected D/beta; excludes validation, selection, state lookup and unrecorded interruption overhead. Operational logs under the recorded independent-problem concurrency.')
        mp.write_text(json.dumps(meta,indent=2),encoding='utf-8')
    for label,prefix in [('digital_twin',''),('ai4i_real','ai4i_real_')]:
        fit=np.load(R/f'revision30_{label}_fit.npz')
        for key0,name in [('hD','matrix_convergence.csv'),('hB','vector_convergence.csv')]:
            pd.DataFrame(fit[key0],columns=['iteration','step','feasibility','l1_norm']).to_csv(R/(prefix+name),index=False)
    unique=audit.drop_duplicates('solve_id')
    # This unversioned table describes the current experiment. The old mixed
    # attribution table has already been frozen under history_revision29/.
    attribution=unique.assign(phase=unique.stage.str.split('/').str[0]).groupby(['phase','task'],sort=False).agg(
        distinct=('solve_id','size'),pure_ppa_met=('converged_all_three','sum'),
        guard_unmet=('reached_iteration_cap','sum')).reset_index()
    attribution['switched_to_lp']=0;attribution['final_met']=attribution.pure_ppa_met
    attribution.to_csv(R/'classification_solver_attribution.csv',index=False)
    sources={p.name:sha(p) for p in [Path(__file__),ROOT/'code/run_experiments.py',ROOT/'code/run_pure_ppa30.py']}
    runtime_limitation=('One vector trajectory required recovery after a Windows I/O interruption. It resumed from the same hash-verified pure-PPA state, preserving the original fixed parameters and three stopping criteria. Recorded times include the observable checkpoint costs restored by the audit; unrecorded failure, waiting and checkpoint-reload overhead is excluded.'
        if (R/'pure_ppa30/failures.jsonl').exists() else None)
    meta=dict(revision='30',numerical_policy='Pure PPA only:19 fresh zero starts plus130 retained already accepted pure-PPA endpoints',
        python=sys.version,platform=platform.platform(),versions={m.__name__:m.__version__ for m in [np,pd,scipy,sklearn,matplotlib,threadpoolctl]},
        iteration_cap=cap,stopping_tolerance=5e-4,normalised_objective_difference_tolerance=1e-3,
        step_policy='same analytic spectral upper bounds; mu=1/Lbar; eta=1.01*Lbar; fixed throughout each trajectory',
        stopping_rule='step<5e-4 AND positive feasibility violation<5e-4 AND normalised primal-dual objective difference<=1e-3',
        test_based_parameter_selection=False,numerical_budget_uses_test_scores=False,
        data_split_grid_seed_selection_rules_changed=False,global_numpy_seed_for_previously_unseeded_calibration=0,
        unique_subproblem_solves=len(unique),audit_rows=len(audit),all_three_targets_met=bool(unique.converged_all_three.all()),
        pure_ppa_met=int(unique.converged_all_three.sum()),pure_ppa_unmet=int((~unique.converged_all_three).sum()),
        long_run_19_met=int(unique[unique.endpoint_origin.str.startswith('new_')].converged_all_three.sum()),
        retained_pure_ppa=130,LP_used_in_current_classification=False,
        source_sha256=sources,threadpools_during_prediction=pools,
        long_run_manifest_sha256=sha(R/'pure_ppa30/manifest.json'),
        historical_source_metadata='results/history_revision29/classification_environment.json',
        training_seconds_definition='Sum of recorded corrected PPA trajectory durations; long runs started from zero;130 previously accepted pure-PPA costs retained. Recorded checkpoint work is included; validation, prediction evaluation, reloads and unrecorded interruption overhead are excluded. No LP costs in current fits. Operational logs, not controlled speed comparisons.',
        runtime_limitation=runtime_limitation,
        ai4i_comparison_status='exploratory: historical grid expansion followed preliminary test evaluation',
        elapsed_prediction_evaluation_seconds=time.perf_counter()-start,
        counts_by_stage_task=audit.assign(experiment=audit.stage.str.split('/').str[0]).groupby(['experiment','task']).agg(runs=('fit_id','size'),cap_cases=('reached_iteration_cap','sum'),stopping_targets_met=('converged_all_three','sum')).reset_index().to_dict('records'))
    (R/'classification_environment.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps({k:meta[k] for k in ['unique_subproblem_solves','pure_ppa_met','pure_ppa_unmet','long_run_19_met']},indent=2),flush=True)
if __name__=='__main__':main()
