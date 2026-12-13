"""Summarise and freeze finished pure-PPA budgets without running a solver.

Invoke after the runner completes: --stage-cap 2000000 --freeze.
The runner remains immutable between budget extensions. Frozen stage endpoint
files and audits preserve cap-specific evidence before latest.npz is continued.
"""
from pathlib import Path
import argparse,csv,hashlib,json,math,shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/pure_ppa30'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def statehash(x,z,u):
    h=hashlib.sha256()
    for a in [x,z,u]:h.update(np.ascontiguousarray(a,dtype='<f8').tobytes())
    return h.hexdigest()
def dumpcsv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage-cap',type=int,required=True);parser.add_argument('--freeze',action='store_true');args=parser.parse_args()
    manifest=json.loads((OUT/'manifest.json').read_text());assert manifest['iteration_cap']==args.stage_cap
    stage=OUT/'stage_audits'/f'stage_{args.stage_cap}'
    if args.freeze:stage.mkdir(parents=True,exist_ok=True)
    rows=[];trends=[];tails=[]
    prior_dirs=sorted([p for p in (OUT/'stage_audits').glob('stage_*') if p.is_dir() and int(p.name.split('_')[-1])<args.stage_cap],key=lambda p:int(p.name.split('_')[-1]))
    prior_rows={}
    if prior_dirs:
        with (prior_dirs[-1]/'audit.csv').open(newline='',encoding='utf-8-sig') as f:prior_rows={r['problem_id']:r for r in csv.DictReader(f)}
    for p in manifest['problems']:
        folder=OUT/p['problem_id'];path=folder/'latest.npz';assert path.exists(),p['problem_id']
        with np.load(path,allow_pickle=False) as d:
            assert str(d['problem_id'])==p['problem_id'] and str(d['runner_sha256'])==manifest['runner_sha256']
            assert str(d['solution_route'])=='zero_start_fixed_parameter_ppa'
            A,b,S2=d['A'],d['b'],d['S2'];x,z,u=d['x'],d['z'],d['u'];lam,mu,eta=(float(d[k]) for k in ['lam','mu','eta'])
            L=lambda v:(A@v@S2+S2@v@A)*.5 if S2.size else A@v
            adj=lambda v:L(v) if S2.size else A.T@v
            dual=-u;dual=dual/max(1.,float(np.max(np.abs(adj(dual)))))
            pobj=float(np.abs(x).sum());dobj=-float(np.sum(dual*b))-lam*float(np.abs(dual).sum())
            feas=max(0.,float(np.max(np.abs(L(x)-b)))-lam);gap=abs(pobj-dobj)/max(1.,abs(pobj),abs(dobj))
            px,pz,pu=(d[k] for k in ['previous_x','previous_z','previous_u'])
            step=math.sqrt(sum(float(np.sum((v-v0)**2)) for v,v0 in [(x,px),(z,pz),(u,pu)]))
            it=int(d['iterations']);passed=step<5e-4 and feas<5e-4 and gap<=1e-3
            assert passed==bool(d['converged'])
            assert passed or it>=args.stage_cap,(p['problem_id'],it,'unfinished budget')
            assert statehash(x,z,u)==str(d['state_sha256'])
            v=px+adj(pu)/eta;xx=np.sign(v)*np.maximum(np.abs(v)-1/eta,0.)
            zz=np.clip(pz-pu/mu,-lam,lam);uu=pu-(mu/2)*(2*(L(xx)-zz-b)-(L(px)-pz-b))
            transition_error=max(float(np.max(np.abs(a-c))) for a,c in [(x,xx),(z,zz),(u,uu)])
            assert transition_error<1e-9
            assert max(abs(step-float(d['step'])),abs(feas-float(d['feasibility'])),abs(gap-float(d['objective_difference'])))<1e-9
            bound=float(np.linalg.norm(A,2))*(float(np.linalg.norm(S2,2)) if S2.size else 1.)
            ratio=eta/(mu*bound*bound);assert ratio>1.
            with np.load(folder/'archive/iteration-00000000.npz',allow_pickle=False) as zero:
                assert int(zero['iterations'])==0 and all(np.count_nonzero(zero[k])==0 for k in ['x','z','u'])
                assert str(zero['state_sha256'])==str(d['zero_state_sha256'])
            validation=json.loads((folder/'validation.json').read_text());assert validation['passed']
            result=json.loads((folder/'result.json').read_text());assert result['iterations']==it
            raw_seconds=result.get('solve_seconds_including_final_checkpoint',result.get('solve_seconds'))
            prior_write_seconds=0.;prior_write_records=[]
            for old_stage in sorted((OUT/'stage_audits').glob('stage_*')):
                if not old_stage.is_dir() or int(old_stage.name.split('_')[-1])>=args.stage_cap:continue
                old_result_path=old_stage/'checkpoints'/p['problem_id']/'result.json'
                if not old_result_path.exists():continue
                old_result=json.loads(old_result_path.read_text())
                if old_result['status']=='iteration_cap' and it>int(old_result['iterations']):
                    increment=old_result['solve_seconds_including_final_checkpoint']-old_result['checkpoint_solve_seconds']
                    assert increment>=0.
                    prior_write_seconds+=increment
                    prior_write_records.append(dict(stage=old_stage.name,iterations=old_result['iterations'],seconds=increment,result_sha256=sha(old_result_path)))
            incident_io=0.;incident_references=[]
            for incident_path in (OUT/'incidents').glob('*/incident_observation.json'):
                incident=json.loads(incident_path.read_text())
                if incident['problem_id']==p['problem_id'] and it>incident['last_persisted_iteration']:
                    incident_io+=incident['known_interruption_checkpoint_io_seconds']
                    incident_references.append(str(incident_path.relative_to(ROOT)).replace('\\','/'))
            actual_seconds=raw_seconds+prior_write_seconds+incident_io
            row=dict(problem_id=p['problem_id'],checkpoint_id=p['problem_id'],checkpoint_path=str(path.relative_to(ROOT)).replace('\\','/'),checkpoint_sha256=sha(path),
                source_checkpoint_sha256=p['source_checkpoint_sha256'],source_audit_sha256=manifest['source_audit_sha256'],
                solve_id=p['solve_id'],experiment=p['experiment'],task=p['task'],regularisation_constant=p['regularisation_constant'],data_sha256=p['data_sha256'],
                p=len(b),lambda_value=lam,mu=mu,eta=eta,operator_upper_bound=bound,eta_over_mu_upper_bound_squared=ratio,
                strict_condition_satisfied=ratio>1.,initialisation='x=z=u=0',solution_route='zero_start_fixed_parameter_ppa',
                iteration_cap=args.stage_cap,max_iter=args.stage_cap,iterations=it,ordinary_ppa_iterations=it,
                stopping_tolerance=5e-4,objective_tolerance=1e-3,step=step,feasibility=feas,
                objective_difference=gap,normalised_primal_dual_difference=gap,l1_objective=pobj,dual_feasible_lower_bound=dobj,
                converged_all_three=passed,converged_step_feasibility=step<5e-4 and feas<5e-4,
                satisfies_feasibility_and_objective_targets=feas<5e-4 and gap<=1e-3,
                reached_iteration_cap=not passed and it>=args.stage_cap,guard_unmet=not passed and it>=args.stage_cap,
                checkpoint_solve_seconds=float(d['solve_seconds']),raw_solver_seconds=raw_seconds,
                prior_stage_final_checkpoint_write_seconds=prior_write_seconds,solve_seconds=actual_seconds,
                interruption_checkpoint_io_seconds=incident_io,
                unmeasured_failure_recovery_overhead=bool(incident_references),incident_evidence=';'.join(incident_references),
                validation_seconds=validation['comparison_seconds'],runner_sha256=manifest['runner_sha256'],
                state_sha256=str(d['state_sha256']),zero_state_sha256=str(d['zero_state_sha256']),
                prefix300_checkpoint_path=str((folder/'archive/iteration-00000300.npz').relative_to(ROOT)).replace('\\','/'),
                prefix300_checkpoint_sha256=sha(folder/'archive/iteration-00000300.npz'),final_transition_max_error=transition_error,
                ppa_tail_iterations=0,active_lp_columns=0,refinement_seconds=0.)
            rows.append(row)
            h=d['history'];milestones=sorted(set([20000,50000,100000,200000,500000,1000000,1500000,2000000,args.stage_cap,it]+list(range(2500000,args.stage_cap+1,500000))))
            for milestone in milestones:
                match=h[h[:,0]==milestone]
                if len(match):
                    q=match[-1];trends.append(dict(problem_id=p['problem_id'],experiment=p['experiment'],task=p['task'],regularisation_constant=p['regularisation_constant'],iteration=int(q[0]),step=float(q[1]),feasibility=float(q[2]),normalised_primal_dual_difference=float(q[3]),l1_objective=float(q[4]),dual_feasible_lower_bound=float(q[5]),all_three=bool(q[1]<5e-4 and q[2]<5e-4 and q[3]<=1e-3)))
            uniform=h[(h[:,0]%50)==0]
            tail=uniform[(uniform[:,0]>max(0,it-500000))&(uniform[:,0]<=it)]
            before=uniform[(uniform[:,0]>max(0,it-1000000))&(uniform[:,0]<=max(0,it-500000))]
            old=prior_rows.get(p['problem_id'])
            tr=dict(problem_id=p['problem_id'],experiment=p['experiment'],task=p['task'],regularisation_constant=p['regularisation_constant'],terminal_iteration=it,converged_all_three=passed,
                prior_stage_cap=int(old['iteration_cap']) if old else '',prior_iterations=int(old['iterations']) if old else '',
                prior_feasibility=float(old['feasibility']) if old else '',prior_objective_difference=float(old['normalised_primal_dual_difference']) if old else '',
                final_feasibility=feas,final_objective_difference=gap,tail_sampling='uniform iteration multiples of 50; irregular candidate records excluded',tail_samples=len(tail))
            for key,column in [('step',1),('feasibility',2),('objective_difference',3)]:
                for statistic,func in [('min',np.min),('median',np.median),('max',np.max)]:tr['tail_500k_'+key+'_'+statistic]=float(func(tail[:,column])) if len(tail) else ''
                tr['previous_500k_'+key+'_median']=float(np.median(before[:,column])) if len(before) else ''
            if old and it>int(old['iterations']):
                tr['incremental_corrected_seconds']=actual_seconds-float(old['solve_seconds'])
                tr['incremental_iterations']=it-int(old['iterations'])
                tr['additional_seconds_to_10M_linear_projection']=tr['incremental_corrected_seconds']/tr['incremental_iterations']*max(0,10000000-it) if not passed else 0.
            else:tr.update(incremental_corrected_seconds=0.,incremental_iterations=0,additional_seconds_to_10M_linear_projection=0.)
            tails.append(tr)
        if args.freeze:
            target=stage/'checkpoints'/path.parent.name/'terminal.npz';target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha(target)==sha(path),'Frozen stage must not be changed'
            else:shutil.copyfile(path,target)
    summary=dict(stage_cap=args.stage_cap,unique_tasks=len(rows),converged=sum(r['converged_all_three'] for r in rows),
        guard_unmet=sum(r['guard_unmet'] for r in rows),source_audit_sha256=manifest['source_audit_sha256'],runner_sha256=manifest['runner_sha256'],
        by_task={task:dict(tasks=sum(r['task']==task for r in rows),converged=sum(r['converged_all_three'] for r in rows if r['task']==task),
                          summed_checkpoint_seconds=sum(r['checkpoint_solve_seconds'] for r in rows if r['task']==task)) for task in ['D','beta']},
        cost_note=manifest['runtime_definition']+' raw_solver_seconds is the current cumulative runner result including its final checkpoint write. solve_seconds adds each earlier frozen capped-stage final-checkpoint write overhead only if that task was actually continued beyond the old endpoint, plus independently measurable interruption-checkpoint I/O. When flagged, failed status publication/exception/reload overhead lacks a complete monotonic clock and is separately disclosed as unmeasured; solve_seconds is not an absolute all-overhead end-to-end clock. Validation is separately reported and excluded.',
        maximum_final_transition_error=max(r['final_transition_max_error'] for r in rows),rows=rows)
    summary['resource_observations']=dict(archive_bytes=sum(f.stat().st_size for f in OUT.glob('*/archive/*.npz')),
        output_bytes_before_freeze=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()),
        disk_free_bytes=shutil.disk_usage(OUT).free,
        phase_wall_seconds_from_filesystem_timestamps=max((OUT/r['problem_id']/'result.json').stat().st_mtime for r in rows)-(OUT/'manifest.json').stat().st_mtime,
        summed_corrected_task_seconds=sum(r['solve_seconds'] for r in rows),
        wall_time_note='Filesystem last-write interval from phase manifest to last result; includes parallel dispatch and validation, unlike summed trajectory costs. Later-stage already-converged result files retain their original times.')
    launches=OUT/'phase_execution_log.json'
    if launches.exists():
        records=json.loads(launches.read_text())
        same=[r for r in records if r['iteration_cap']==args.stage_cap]
        if same:
            first=min(r['launch_epoch'] for r in same)
            summary['resource_observations']['phase_wall_seconds_from_filesystem_timestamps']=max((OUT/r['problem_id']/'result.json').stat().st_mtime for r in rows)-first
            summary['resource_observations']['wall_time_note']='First recorded stage launch to last terminal result, including interruptions, dispatch, validation and recovery; recorded separately from successful-trajectory solve costs.'
    summary['uniform_10M_projection']=dict(additional_summed_task_seconds=sum(t['additional_seconds_to_10M_linear_projection'] for t in tails),
        ideal_parallel_seconds=sum(t['additional_seconds_to_10M_linear_projection'] for t in tails)/manifest['workers'],
        note='Projects only currently unmet tasks at their measured prior-stage per-iteration wall cost, divided by four workers. Does not guarantee acceptance, and growing archive/history I/O or dense near-target checks can increase runtime.')
    lines=[f'# Pure PPA stage {args.stage_cap}',f"{summary['converged']}/19 pass all three unchanged numerical criteria; {summary['guard_unmet']} reach the common guard unmet.",'',
        '|Experiment|Task|constant|feasibility at 1M|objective difference at 1M|terminal iteration|terminal feasibility|terminal objective difference|passed|',
        '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        one=[t for t in trends if t['problem_id']==r['problem_id'] and t['iteration']==1000000]
        vals=[format(one[0][key],'.8g') if one else 'passed before 1M' for key in ['feasibility','normalised_primal_dual_difference']]
        lines.append('|'+ '|'.join([r['experiment'],r['task'],r['regularisation_constant']]+vals+[str(r['iterations']),format(r['feasibility'],'.8g'),format(r['objective_difference'],'.8g'),str(r['converged_all_three'])])+'|')
    lines+=['',json.dumps(summary['resource_observations'],indent=2),'',summary['cost_note']]
    (OUT/'stage_report.md').write_text('\n'.join(lines),encoding='utf-8')
    dumpcsv(OUT/'audit.csv',rows);dumpcsv(OUT/'residual_trends.csv',trends);dumpcsv(OUT/'tail_diagnostics.csv',tails);(OUT/'audit_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if args.freeze:
        for file in ['manifest.json','run_summary.json','completed.json','audit.csv','audit_summary.json','residual_trends.csv','tail_diagnostics.csv','stage_report.md']:
            dest=stage/file
            if dest.exists():assert sha(dest)==sha(OUT/file),'Frozen stage content differs'
            else:shutil.copyfile(OUT/file,dest)
        for p in manifest['problems']:
            folder=OUT/p['problem_id'];dest=stage/'checkpoints'/p['problem_id']
            for file in ['result.json','validation.json','events.jsonl']:
                if not (dest/file).exists():shutil.copyfile(folder/file,dest/file)
        resolution=dict(note='audit.csv retains the live-path spelling at capture time. For this immutable stage use the frozen terminal path below, with the identical original checkpoint bytes and SHA256.',
            checkpoints=[dict(problem_id=r['problem_id'],captured_live_checkpoint_path=r['checkpoint_path'],
                frozen_checkpoint_path=str((stage/'checkpoints'/r['problem_id']/'terminal.npz').relative_to(ROOT)).replace('\\','/'),
                checkpoint_sha256=r['checkpoint_sha256']) for r in rows])
        (stage/'checkpoint_resolution.json').write_text(json.dumps(resolution,indent=2),encoding='utf-8')
        dumpcsv(OUT/'stage_audits'/f'stage_{args.stage_cap}.csv',rows)
        ledger_path=OUT/'budget_protocol.json'
        ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(initial_iteration_cap=2000000,
            initialisation='all nineteen trajectories start with x=z=u=0',
            continuation_rule='Every task still unmet at a completed budget receives the same next training-side iteration guard. Passed tasks stop. No classification test score determines a numerical budget.',
            runner_sha256=manifest['runner_sha256'],stage_history=[])
        stage_entry=dict(iteration_cap=args.stage_cap,converged=summary['converged'],guard_unmet=summary['guard_unmet'],
            frozen_directory=str(stage.relative_to(ROOT)).replace('\\','/'),audit_sha256=sha(stage/'audit.csv'),
            manifest_sha256=sha(stage/'manifest.json'),run_summary_sha256=sha(stage/'run_summary.json'))
        existing=[s for s in ledger['stage_history'] if s['iteration_cap']==args.stage_cap]
        if existing:assert existing==[stage_entry]
        else:ledger['stage_history'].append(stage_entry)
        ledger['latest_completed_iteration_cap']=args.stage_cap
        ledger['numerical_run_complete']=args.stage_cap==ledger.get('final_authorised_iteration_cap')
        ledger_path.write_text(json.dumps(ledger,indent=2),encoding='utf-8')
        shutil.copyfile(ledger_path,stage/'budget_protocol.json')
        for file in ['phase_execution_log.json','failures.jsonl']:
            if (OUT/file).exists():shutil.copyfile(OUT/file,stage/file)
        if (OUT/'incidents').exists() and not (stage/'incidents').exists():shutil.copytree(OUT/'incidents',stage/'incidents')
    print(json.dumps({k:summary[k] for k in ['stage_cap','unique_tasks','converged','guard_unmet','by_task','maximum_final_transition_error']},indent=2))
if __name__=='__main__':main()
