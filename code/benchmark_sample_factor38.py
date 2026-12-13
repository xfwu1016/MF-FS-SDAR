"""Audit and separately time an optional factor backend of the same PPA map.

Default: correctness audit only. --timing adds controlled single-host fixed
budgets; it must be run with other numerical jobs stopped. --write stores
the diagnostic artifacts. No original data, predictions or fits are changed.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,platform,sys,time
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
try:
    from threadpoolctl import threadpool_info,threadpool_limits
except ImportError:
    from contextlib import nullcontext
    def threadpool_limits(limits):
        return nullcontext()
    def threadpool_info():
        return None
    if '--timing' in sys.argv:
        raise SystemExit("Install threadpoolctl for controlled timings.")
from sample_factor38 import (FactorOperator,DenseOperator,benchmark_instance,columns,
                             ppa_step,diagnostics,metric_norm)

ROOT=Path(__file__).resolve().parents[1]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def maxdiff(left,right):return max(float(np.max(np.abs(a-b))) for a,b in zip(left,right))
def same(a,b,atol=2e-10):
    if not np.allclose(a,b,atol=atol,rtol=2e-11):raise ValueError('Independent action/state comparison failed')

class Float32FactorOperator(FactorOperator):
    """Deliberately approximate factor products; PPA state remains binary64."""
    def __init__(self,first,second,alpha,gamma):
        super().__init__(first,second,alpha,gamma)
        self.first=self.first.astype(np.float32)
        self.second=self.second.astype(np.float32)

    def action(self,value,*,symmetric=False,groups=None):
        return super().action(np.asarray(value,dtype=np.float32),symmetric=symmetric,groups=groups).astype(np.float64)

    def adjoint(self,value,*,symmetric=False,groups=None):
        return super().adjoint(np.asarray(value,dtype=np.float32),symmetric=symmetric,groups=groups).astype(np.float64)

def operator_audit():
    rng=np.random.default_rng(38002)
    rows=[]
    for p,r1,r2,alpha,gamma in [(13,4,6,0.,0.),(17,5,7,.1,.2),(16,5,8,.15,0.)]:
        f,g=rng.normal(size=(p,r1)),rng.normal(size=(p,r2))
        factor=FactorOperator(f,g,alpha,gamma)
        a=alpha*np.eye(p)+f@f.T;c=gamma*np.eye(p)+g@g.T
        dense=DenseOperator(a,c)
        d,u=rng.normal(size=(p,p)),rng.normal(size=(p,p))
        partition=columns(p,4)
        actual=factor.action(d)
        expected=dense.action(d)
        same(actual,expected)
        same(factor.action(d,groups=partition),expected)
        summed=np.zeros_like(d)
        for j in partition:
            block=rng.normal(size=(p,len(j)))
            filled=np.zeros_like(d);filled[:,j]=block
            forward=factor.forward_block(block,j)
            same(forward,dense.action(filled))
            prepared=factor.adjoint_preparation(u)
            adjoint=factor.adjoint_block(prepared,j)
            same(adjoint,dense.action(u)[:,j])
            same(np.sum(forward*u),np.sum(block*adjoint),atol=2e-9)
            summed+=factor.forward_block(d[:,j],j)
        same(summed,expected)
        sym=.5*(d+d.T)
        same(factor.action(sym,symmetric=True),dense.action(sym))
        same(factor.action(sym,symmetric=True,groups=partition),dense.action(sym))
        rows.append(dict(p=p,r1=r1,r2=r2,alpha=alpha,gamma=gamma,
                         nonsymmetric_max_error=float(np.max(np.abs(actual-expected))),
                         symmetric_max_error=float(np.max(np.abs(factor.action(sym,symmetric=True)-dense.action(sym))))))
    # Small integer inputs make the doubled polynomial identities exact in int64.
    f=rng.integers(-2,3,size=(5,2));g=rng.integers(-2,3,size=(5,3))
    d=rng.integers(-2,3,size=(5,5));u=rng.integers(-2,3,size=(5,5))
    a=2*np.eye(5,dtype=np.int64)+f@f.T;c=3*np.eye(5,dtype=np.int64)+g@g.T
    doubled=a@d@c+c@d@a
    expanded=(12*d+2*(d@g@g.T+g@g.T@d)+3*(f@f.T@d+d@f@f.T)
              +f@(f.T@d@g)@g.T+g@(g.T@d@f)@f.T)
    assert np.array_equal(doubled,expanded)
    assert int(np.sum(doubled*u))==int(np.sum(d*(a@u@c+c@u@a)))
    return dict(passed=True,operator_cases=rows,exact_integer_polynomial_and_adjoint=True,
                integer_max_absolute_intermediate=int(np.max(np.abs(expanded))))

def trajectory_audit():
    item=benchmark_instance(100)
    dense,factor=item['dense'],item['factor'];b,lam,mu,eta=(item[n] for n in ('b','lam','mu','eta'))
    mixed=Float32FactorOperator(item['F1'],item['F2'],factor.alpha,factor.gamma)
    states={key:tuple(v.copy() for v in item['initial']) for key in ('dense','factor1','factor4','mixed32')}
    operators={'dense':dense,'factor1':factor,'factor4':factor,'mixed32':mixed}
    groups={'dense':columns(100,1),'factor1':columns(100,1),'factor4':columns(100,4),'mixed32':columns(100,4)}
    residuals={key:op.action(states[key][0],symmetric=True,groups=groups[key])-states[key][1]-b for key,op in operators.items()}
    largest={key:0. for key in states};largest_diag={key:0. for key in states}
    largest_sym={key:0. for key in states};bounds={key:0. for key in states};max_bound_excess=0.
    final_diagnostics={};records=[]
    for step in range(1,301):
        before={key:state for key,state in states.items()}
        products={}
        for key,op in operators.items():
            state,residual,product=ppa_step(op,states[key],residuals[key],b,lam,mu,eta,groups=groups[key])
            if key!='dense':
                previous=states[key]
                original_old=dense.action(previous[0])-previous[1]-b
                reference_step,_,_=ppa_step(dense,previous,original_old,b,lam,mu,eta,groups=columns(100,1),symmetric=False)
                ex=state[0]-reference_step[0];ez=state[1]-reference_step[1]
                s_old=residuals[key]-original_old
                original_new=dense.action(state[0])-state[1]-b
                s_new=residual-original_new
                h=state[2]-(previous[2]-.5*mu*(2*residual-residuals[key]))
                combined=h-mu*s_new+.5*mu*s_old
                delta=np.sqrt(eta*float(np.sum(ex*ex))+mu*float(np.sum(ez*ez)))+np.sqrt(2/mu)*float(np.linalg.norm(combined))
                bounds[key]+=delta
            states[key],residuals[key],products[key]=state,residual,product
            final_diagnostics[key]=diagnostics(op,state,before[key],product,b,lam,groups=groups[key])
            largest_sym[key]=max(largest_sym[key],max(float(np.max(np.abs(q-q.T))) for q in state))
        for key in ('factor1','factor4','mixed32'):
            largest[key]=max(largest[key],maxdiff(states[key],states['dense']))
            same(np.asarray(list(final_diagnostics[key].values())),np.asarray(list(final_diagnostics['dense'].values())),atol=2e-3 if key=='mixed32' else 2e-10)
            largest_diag[key]=max(largest_diag[key],max(abs(final_diagnostics[key][n]-final_diagnostics['dense'][n]) for n in final_diagnostics[key]))
            distance=metric_norm(tuple(a-bb for a,bb in zip(states[key],states['dense'])),dense,mu,eta)
            max_bound_excess=max(max_bound_excess,distance-bounds[key])
            if distance>bounds[key]+2e-11:raise ValueError('Observed H-distance exceeds accumulated defect envelope plus stated floating check tolerance')
        if step in (1,10,100,300):
            records.append(dict(iteration=step,dense_nonzero=int(np.count_nonzero(states['dense'][0])),
                                max_state_error_factor1=maxdiff(states['factor1'],states['dense']),
                                max_state_error_factor4=maxdiff(states['factor4'],states['dense']),
                                max_state_error_mixed32=maxdiff(states['mixed32'],states['dense']),
                                H_distance_mixed32=metric_norm(tuple(a-bb for a,bb in zip(states['mixed32'],states['dense'])),dense,mu,eta),
                                accumulated_defect_factor1=bounds['factor1'],accumulated_defect_factor4=bounds['factor4'],
                                accumulated_defect_mixed32=bounds['mixed32']))
    assert np.count_nonzero(item['initial'][0]) and np.count_nonzero(states['dense'][0])
    assert max(largest[key] for key in ('factor1','factor4'))<2e-10
    assert max(largest_sym[key] for key in ('dense','factor1','factor4'))<2e-10
    assert 1e-9<largest['mixed32']<2e-3 and bounds['mixed32']>1e-7
    return dict(passed=True,p=100,rank=59,ridge=.1,iterations=300,
                initial_nonzero=int(np.count_nonzero(item['initial'][0])),
                terminal_nonzero=int(np.count_nonzero(states['dense'][0])),
                mu=mu,eta=eta,factor_norm_bound=item['upper'],
                dense_covariance_norm_product=dense.norm_bound(),
                safe_step_margin=eta-mu*dense.norm_bound()**2,
                maximum_state_errors=largest,maximum_diagnostic_errors=largest_diag,
                maximum_symmetry_errors=largest_sym,accumulated_defect_envelopes=bounds,
                maximum_H_distance_minus_envelope=max_bound_excess,
                floating_envelope_check_tolerance=2e-11,
                mixed_precision_scope='Factors and factor products rounded to binary32; primal/residual/multiplier state and soft-threshold/projection updates remain binary64. This deliberately approximate computed trajectory illustrates the existing defect bound and is not used in classification or controlled timings.',
                final_diagnostics=final_diagnostics,checkpoints=records,
                scope='Numerical same-map fidelity and observed defect accounting; not classification or time-to-tolerance evidence.')

def one_run(item,method,iterations):
    operator=item['dense'] if method=='dense' else item['factor']
    group_count=4 if method=='factor_K4' else 1
    partition=columns(operator.p,group_count)
    state=tuple(v.copy() for v in item['initial'])
    b,lam,mu,eta=(item[n] for n in ('b','lam','mu','eta'))
    start=time.perf_counter()
    residual=operator.action(state[0],symmetric=True,groups=partition)-state[1]-b
    for _ in range(iterations):
        previous=state
        state,residual,product=ppa_step(operator,state,residual,b,lam,mu,eta,groups=partition)
        diag=diagnostics(operator,state,previous,product,b,lam,groups=partition)
    elapsed=time.perf_counter()-start
    return state,diag,elapsed

def timings():
    raw=[];summary=[];setups=[]
    methods=('dense','factor_K1','factor_K4')
    for p in (100,400,700):
        begin=time.perf_counter();item=benchmark_instance(p);setup=time.perf_counter()-begin
        setups.append(dict(p=p,rank=59,common_input_construction_and_step_setup_seconds=setup,
                           factor_input_bytes=item['F1'].nbytes+item['F2'].nbytes,
                           dense_covariance_bytes=item['A'].nbytes+item['C'].nbytes,
                           note='Setup excluded from repeated fixed-budget durations; all methods receive prebuilt inputs.'))
        for method in methods:one_run(item,method,1)
        reference,reference_diag,_=one_run(item,'dense',10)
        assert np.count_nonzero(reference[0])>0
        for rep in range(1,4):
            order=methods if rep%2 else tuple(reversed(methods))
            for sequence,method in enumerate(order,1):
                state,diag,seconds=one_run(item,method,10)
                same(np.asarray(list(diag.values())),np.asarray(list(reference_diag.values())))
                error=maxdiff(state,reference)
                assert error<2e-10
                raw.append(dict(p=p,rank=59,ridge=.1,method=method,K=4 if method=='factor_K4' else 1,
                                repetition=rep,order_in_repetition=sequence,iterations=10,seconds=seconds,
                                max_state_error=error,terminal_nonzero=int(np.count_nonzero(state[0])),
                                mu=item['mu'],eta=item['eta'],**diag))
        for method in methods:
            runs=[q for q in raw if q['p']==p and q['method']==method]
            median=sorted(runs,key=lambda q:q['seconds'])[1]
            summary.append(dict(p=p,rank=59,ridge=.1,method=method,K=median['K'],iterations=10,repetitions=3,
                                median_seconds=median['seconds'],minimum_seconds=min(q['seconds'] for q in runs),
                                maximum_seconds=max(q['seconds'] for q in runs),
                                sd_seconds=float(np.std([q['seconds'] for q in runs],ddof=1)),
                                max_state_error=max(q['max_state_error'] for q in runs),
                                terminal_nonzero=median['terminal_nonzero']))
        baseline=next(q['median_seconds'] for q in summary if q['p']==p and q['method']=='dense')
        for row in summary:
            if row['p']==p:row['speed_ratio_dense_over_backend']=baseline/row['median_seconds']
        print('Controlled factor-backend timing completed at p='+str(p),flush=True)
    return raw,summary,setups

def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing',action='store_true')
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    if args.timing and threadpool_info() is None: raise SystemExit("Install threadpoolctl for controlled timings.")
    with threadpool_limits(limits=1):
        report=dict(passed=True,revision=38,scope='Optional low-rank-plus-ridge covariance backend, with fixed PPA parameters and unchanged update map.',
                    operator_audit=operator_audit(),trajectory_audit=trajectory_audit(),
                    input_scope='New synthetic factor-defined operators only. Materialised FF.T arrays are binary64 approximations; frozen classification arrays and all149 trajectories are untouched.',
                    environment=dict(python=sys.version,platform=platform.platform(),threadpools=threadpool_info()),
                    source_sha256={n:sha(ROOT/'code'/n) for n in ('sample_factor38.py','benchmark_sample_factor38.py')})
        if args.timing:
            raw,summary,setup=timings()
            report['timing_summary']=summary;report['setup']=setup
            report['timing_scope']=('Single-host sequential backend comparison with one BLAS thread; ten updates plus all three diagnostics each step; setup and final independent checks excluded. K4 denotes four column groups with centrally reused contractions, not four processes or a parallel speedup. Three repetitions with reversed method order on repetition2; one-update warmup for each method.')
            if args.write:
                write_csv(ROOT/'results/sample_factor38_timing_raw.csv',raw)
                write_csv(ROOT/'results/sample_factor38_timing.csv',summary)
                report['timing_raw_sha256']=sha(ROOT/'results/sample_factor38_timing_raw.csv')
                report['timing_csv_sha256']=sha(ROOT/'results/sample_factor38_timing.csv')
    if args.write:
        target=ROOT/'results/sample_factor38_summary.json'
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))

if __name__=='__main__':main()
