"""Nineteen zero-start fixed-parameter PPA trajectories, without an LP phase.

Only the symmetric invariant-subspace operator evaluation is optimised.
No old solver is imported. A discarded 300-step full-operator comparison is
mandatory before each formal trajectory. Run with bundled Python and BLAS1.
"""
from pathlib import Path
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse,concurrent.futures,csv,hashlib,json,math,multiprocessing,shutil,time
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'revision29'
OUT=ROOT/'results/pure_ppa30'
PURE='zero_start_fixed_parameter_ppa'
TOL=5e-4;OTOL=1e-3

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state_hash(x,z,u):
    h=hashlib.sha256()
    for a in (x,z,u):h.update(np.ascontiguousarray(a,dtype='<f8').tobytes())
    return h.hexdigest()
def atomic_json(p,value):
    tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def event(p,value):
    with p.open('a',encoding='utf-8') as f:f.write(json.dumps(value,allow_nan=False)+'\n')
def fullop(y,A,S2):return .5*(A@y@S2+S2@y@A) if S2.size else A@y
def adjoint(y,A,S2):return fullop(y,A,S2) if S2.size else A.T@y
def diagnostics(x,u,A,b,S2,lam):
    residual=fullop(x,A,S2)-b
    dual=-u;dual=dual/max(1.,float(np.max(np.abs(adjoint(dual,A,S2)))))
    primal=float(np.abs(x).sum());dualobj=-float(np.sum(dual*b))-lam*float(np.abs(dual).sum())
    return max(0.,float(np.max(np.abs(residual)))-lam),abs(primal-dualobj)/max(1.,abs(primal),abs(dualobj)),primal,dualobj

class Iteration:
    def __init__(self,A,b,S2,lam,mu,eta):
        self.A=A;self.b=b;self.S2=S2;self.lam=lam;self.mu=mu;self.eta=eta
        self.inveta=1./eta;self.invmu=1./mu
        self.tmp=np.empty_like(b);self.prod=np.empty_like(b);self.adj=np.empty_like(b)
        self.dx=np.empty_like(b);self.dz=np.empty_like(b);self.du=np.empty_like(b)
        self.res=np.empty_like(b);self.prev=np.empty_like(b)
    def op(self,y,out,adj=False):
        if self.S2.size:
            np.matmul(self.A,y,out=self.tmp);np.matmul(self.tmp,self.S2,out=self.prod)
            np.add(self.prod,self.prod.T,out=out);out*=.5
        else:np.matmul(self.A.T if adj else self.A,y,out=out)
    def initialise(self,x,z):
        self.op(x,self.prev);self.prev-=z;self.prev-=self.b
    def update(self,x,z,u,xn,zn,un):
        self.op(u,self.adj,True)
        np.multiply(self.adj,self.inveta,out=xn);xn+=x
        # Exact soft threshold, using two reusable buffers.
        np.abs(xn,out=self.dx);self.dx-=self.inveta;np.maximum(self.dx,0.,out=self.dx)
        np.sign(xn,out=xn);xn*=self.dx
        np.multiply(u,-self.invmu,out=zn);zn+=z;np.clip(zn,-self.lam,self.lam,out=zn)
        self.op(xn,self.res);self.res-=zn;self.res-=self.b
        np.multiply(self.res,2.,out=un);un-=self.prev;un*=(-self.mu*.5);un+=u
        np.subtract(xn,x,out=self.dx);np.subtract(zn,z,out=self.dz);np.subtract(un,u,out=self.du)
        step=math.sqrt(float(self.dx.ravel()@self.dx.ravel()+self.dz.ravel()@self.dz.ravel()+self.du.ravel()@self.du.ravel()))
        self.prev[:]=self.res
        # L(xn)-b = res+zn; using the residual avoids another operator call.
        np.add(self.res,zn,out=self.dx)
        feas=max(0.,float(np.max(np.abs(self.dx)))-self.lam)
        return step,feas

def validate(A,b,S2,lam,mu,eta):
    fast=Iteration(A,b,S2,lam,mu,eta)
    x=np.zeros_like(b);z=x.copy();u=x.copy();xn=x.copy();zn=x.copy();un=x.copy();fast.initialise(x,z)
    rx=x.copy();rz=x.copy();ru=x.copy();rp=fullop(rx,A,S2)-rz-b
    errors=[];tick=time.perf_counter()
    for it in range(1,301):
        fast.update(x,z,u,xn,zn,un);x,xn=xn,x;z,zn=zn,z;u,un=un,u
        v=rx+adjoint(ru,A,S2)/eta
        rxx=np.sign(v)*np.maximum(np.abs(v)-1/eta,0.)
        rzz=np.clip(rz-ru/mu,-lam,lam)
        rr=fullop(rxx,A,S2)-rzz-b;ruu=ru-(mu/2)*(2*rr-rp)
        rx,rz,ru,rp=rxx,rzz,ruu,rr
        errors.append(max(float(np.max(np.abs(a-c))) for a,c in [(x,rx),(z,rz),(u,ru)]))
    elapsed=time.perf_counter()-tick
    scale=max(1.,float(np.max(np.abs(rx))),float(np.max(np.abs(rz))),float(np.max(np.abs(ru))))
    assert max(errors)<=1e-10*scale,(max(errors),scale)
    return dict(steps=300,zero_start=True,maximum_full_state_absolute_error=max(errors),relative_to_max_state=max(errors)/scale,passed=True,comparison_seconds=elapsed,reference='original four-product full matrix operator; original update expression',implementation='symmetric two-product evaluation, fixed parameters, in-place buffers')

def worker(problem,cap):
    with threadpool_limits(limits=1):return run_problem(problem,cap)

def run_problem(problem,cap):
    name=problem['problem_id'];folder=OUT/name;folder.mkdir(exist_ok=True)
    (folder/'archive').mkdir(exist_ok=True)
    src=SOURCE/'results/continuation_states'/(name+'.npz')
    assert digest(src)==problem['source_checkpoint_sha256']
    with np.load(src,allow_pickle=False) as d:
        A,b,S2=d['A'].copy(),d['b'].copy(),d['S2'].copy()
        lam,mu,eta=(float(d[k]) for k in ['lam','mu','eta'])
    source_hash=digest(Path(__file__))
    validation=validate(A,b,S2,lam,mu,eta)
    validation.update(problem_id=name,runner_sha256=source_hash,threadpools=threadpool_info())
    atomic_json(folder/'validation.json',validation)
    latest=folder/'latest.npz';events=folder/'events.jsonl';start=0;elapsed=0.;history=[]
    x=np.zeros_like(b);z=x.copy();u=x.copy();px=x.copy();pz=x.copy();pu=x.copy()
    zero_hash=state_hash(x,z,u);last_hash=zero_hash;last_it=0
    if latest.exists():
        with np.load(latest,allow_pickle=False) as d:
            assert str(d['problem_id'])==name and str(d['runner_sha256'])==source_hash
            assert str(d['solution_route'])==PURE and str(d['zero_state_sha256'])==zero_hash
            assert float(d['lam'])==lam and float(d['mu'])==mu and float(d['eta'])==eta
            x,z,u=(d[k].copy() for k in ['x','z','u']);px,pz,pu=(d[k].copy() for k in ['previous_x','previous_z','previous_u'])
            start=int(d['iterations']);elapsed=float(d['solve_seconds']);history=d['history'].tolist()
            assert state_hash(x,z,u)==str(d['state_sha256'])
            last_hash=str(d['state_sha256']);last_it=start
            if bool(d['converged']) or start>=cap:return dict(problem_id=name,status='already_converged' if bool(d['converged']) else 'iteration_cap',iterations=start,solve_seconds=elapsed,step=float(d['step']),feasibility=float(d['feasibility']),objective_difference=float(d['objective_difference']))
        event(events,dict(event='resume',problem_id=name,iterations=start,state_sha256=last_hash,checkpoint_sha256=digest(latest),runner_sha256=source_hash,solve_seconds=elapsed))
    else:event(events,dict(event='zero_initialisation',problem_id=name,iterations=0,state_sha256=zero_hash,runner_sha256=source_hash,solution_route=PURE))
    it=start;step=float('inf');feas=0.;gap=0.;primal=0.;dual=0.;obj_it=0;converged=False
    kernel=Iteration(A,b,S2,lam,mu,eta);kernel.initialise(x,z)
    xn=np.empty_like(x);zn=xn.copy();un=xn.copy();tick=time.perf_counter();last_status=tick
    def save(reason):
        nonlocal last_hash,last_it
        solve_seconds=elapsed+time.perf_counter()-tick;current_hash=state_hash(x,z,u)
        predecessor_hash=state_hash(px,pz,pu)
        tmp=folder/'latest.tmp.npz'
        np.savez_compressed(tmp,A=A,b=b,S2=S2,lam=lam,mu=mu,eta=eta,tolerance=TOL,objective_tolerance=OTOL,
            x=x,z=z,u=u,previous_x=px,previous_z=pz,previous_u=pu,iterations=it,history=np.asarray(history,dtype=float).reshape(-1,6),
            step=step,feasibility=feas,objective_difference=gap,l1_objective=primal,dual_feasible_lower_bound=dual,
            converged=converged,solve_seconds=solve_seconds,problem_id=name,solution_route=PURE,runner_sha256=source_hash,
            source_checkpoint_sha256=problem['source_checkpoint_sha256'],zero_state_sha256=zero_hash,
            state_sha256=current_hash,previous_iterate_state_sha256=predecessor_hash,
            previous_checkpoint_state_sha256=last_hash,previous_checkpoint_iteration=last_it,
            iteration_cap=cap,initialisation='x=z=u=0',checkpoint_reason=reason)
        tmp.replace(latest);file_hash=digest(latest)
        if it in [0,300] or it%50000==0 or reason in ['converged','iteration_cap']:
            shutil.copyfile(latest,folder/'archive'/f'iteration-{it:08d}.npz')
        entry=dict(event='checkpoint',problem_id=name,iterations=it,step=step,feasibility=feas,objective_difference=gap,
            l1_objective=primal,dual_feasible_lower_bound=dual,converged=converged,reason=reason,
            state_sha256=current_hash,previous_checkpoint_state_sha256=last_hash,previous_checkpoint_iteration=last_it,
            previous_iterate_state_sha256=predecessor_hash,checkpoint_sha256=file_hash,runner_sha256=source_hash,
            solve_seconds=solve_seconds,mean_iterations_per_second=(it-start)/max(time.perf_counter()-tick,1e-12))
        event(events,entry);atomic_json(folder/'status.json',entry)
        print(json.dumps(entry),flush=True);last_hash=current_hash;last_it=it
    if start==0:
        step=0.;feas,gap,primal,dual=diagnostics(x,u,A,b,S2,lam);history.append([0,step,feas,gap,primal,dual]);save('zero_initialisation')
    for it in range(start+1,cap+1):
        step,feas=kernel.update(x,z,u,xn,zn,un)
        # Old buffers become the exact immediately preceding state, never LP outputs.
        px,pz,pu=x,z,u;x,z,u=xn,zn,un;xn,zn,un=px,pz,pu
        if it%50==0 or (step<TOL and feas<TOL) or it==cap:
            feas,gap,primal,dual=diagnostics(x,u,A,b,S2,lam);obj_it=it
            if not history or history[-1][0]!=it:history.append([it,step,feas,gap,primal,dual])
            converged=step<TOL and feas<TOL and gap<=OTOL
            if converged or it%10000==0 or it==cap or it==300:
                save('converged' if converged else 'iteration_cap' if it==cap else 'zero_prefix_300' if it==300 else 'periodic')
            if converged:break
        if it%100==0:
            now=time.perf_counter()
            if now-last_status>=1.:
                atomic_json(folder/'status.json',dict(event='progress',problem_id=name,iterations=it,step=step,feasibility=feas,
                    objective_difference=gap,objective_iteration=obj_it,solve_seconds=elapsed+now-tick,
                    iterations_per_second=(it-start)/max(now-tick,1e-12),last_checkpoint_iteration=last_it,
                    converged=False,iteration_cap=cap,runner_sha256=source_hash))
                last_status=now
    with np.load(latest,allow_pickle=False) as saved:checkpoint_seconds=float(saved['solve_seconds'])
    result=dict(problem_id=name,status='converged' if converged else 'iteration_cap',iterations=it,step=step,feasibility=feas,
        objective_difference=gap,solve_seconds_including_final_checkpoint=elapsed+time.perf_counter()-tick,
        checkpoint_solve_seconds=checkpoint_seconds,runner_sha256=source_hash,
        solution_route=PURE,iteration_cap=cap)
    atomic_json(folder/'result.json',result)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);parser.add_argument('--max-iter',type=int,default=2000000)
    args=parser.parse_args();OUT.mkdir(exist_ok=True)
    audit=SOURCE/'results/classification_step_audit.csv'
    with audit.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    problems={}
    for row in rows:
        if row['solution_route']=='pure_fixed_parameter_ppa':continue
        key=row['checkpoint_id']
        if key not in problems:
            problems[key]=dict(problem_id=key,source_checkpoint_sha256=row['checkpoint_sha256'],solve_id=row['solve_id'],task=row['task'],
                experiment=row['stage'].split('/')[0],regularisation_constant=row['cD'] if row['task']=='D' else row['cB'],
                data_sha256=row['data_sha256'],lam=float(row['lambda']),mu=float(row['mu']),eta=float(row['eta']),stages=[])
        problems[key]['stages'].append(row['stage'])
    assert len(problems)==19
    selected=[]
    for label in ['digital_twin','ai4i_real']:
        metadata=json.loads((SOURCE/'results'/(label+'_metadata.json')).read_text())
        fit=str(metadata['selected_audit_fit_id']);selected.extend(r['checkpoint_id'] for r in rows if r['fit_id']==fit)
    jobs=sorted(problems.values(),key=lambda p:(0 if p['task']=='beta' else 1 if p['problem_id'] in selected else 2,p['experiment'],float(p['regularisation_constant'])))
    manifest=dict(solution_route=PURE,initialisation='x=z=u=0',iteration_cap=args.max_iter,workers=args.workers,BLAS_threads_per_worker=1,
        tolerance=TOL,objective_tolerance=OTOL,source_audit_sha256=digest(audit),runner_sha256=digest(Path(__file__)),
        problems=jobs,state_hash_definition='SHA256 of concatenated C-contiguous little-endian float64 bytes x,z,u in that order; iteration and problem ID are separate fields',
        checkpoint_interval=10000,archive_interval=50000,history_interval=50,history_columns=['iteration','step','feasibility','normalised_primal_dual_difference','l1_objective','dual_feasible_lower_bound'],
        objective_check_policy='every 50 steps, every step satisfying step and feasibility, and cap; original full operator',
        status_policy='approximately once per second, checked every 100 iterations; objective_iteration explicitly indicates age',
        runtime_definition='Accumulated trajectory wall time includes history, diagnostics, progress writes and earlier checkpoint I/O; checkpoint solve_seconds ends immediately before its own write. Final result also includes final checkpoint I/O. Validation is separate.',
        implementation='fixed original parameters; symmetric-domain two-product operator with preallocated buffers; no LP, Anderson, adaptation, averaging or restart of trajectory')
    mp=OUT/'manifest.json'
    if mp.exists():
        previous=json.loads(mp.read_text());assert previous['runner_sha256']==manifest['runner_sha256'] and previous['source_audit_sha256']==manifest['source_audit_sha256']
    atomic_json(mp,manifest)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(worker,p,args.max_iter):p['problem_id'] for p in jobs};results=[]
        for future in concurrent.futures.as_completed(futures):
            pid=futures[future]
            try:result=future.result()
            except Exception as exc:
                event(OUT/'failures.jsonl',dict(problem_id=pid,error=repr(exc)));raise
            results.append(result);atomic_json(OUT/'completed.json',results);print(json.dumps(dict(event='task_finished',**result)),flush=True)
    atomic_json(OUT/'run_summary.json',dict(tasks=len(results),converged=sum(r['status'] in ['converged','already_converged'] for r in results),results=results))

if __name__=='__main__':main()
