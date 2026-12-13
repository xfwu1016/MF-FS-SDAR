"""Recompute the experiments from seeds and public inputs in a fresh directory."""
from pathlib import Path
import argparse, hashlib, io, os, shutil, subprocess, sys, urllib.request, zipfile

HERE = Path(__file__).resolve().parent
HASH = {'ai4i2020.csv':'dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e',
        'leu.bz2':'2f7dc1c8ea4343b17038e27ff777dad0a87d79a5fa29de54765055cc841cb75b',
        'leu.t.bz2':'582161e3d5112f6c1604d262413acca5e33cad1b3f522c681faeb369e8b4a271'}

def prepare(dest, local):
    for name, digest in HASH.items():
        if local:
            data = (local/name).read_bytes()
        elif name.endswith('.csv'):
            url = 'https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip'
            with urllib.request.urlopen(url, timeout=120) as res:
                with zipfile.ZipFile(io.BytesIO(res.read())) as z:
                    data = z.read(name)
        else:
            url = 'https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/'+name
            with urllib.request.urlopen(url, timeout=120) as res:
                data = res.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('Unexpected SHA-256 for '+name+'; check the published inputs.')
        (dest/name).write_bytes(data)
        print(name, 'verified', flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=['path','simulations','data','classification','full','timing'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, help='Directory with the three public files for offline use')
    p.add_argument('--max-iter', type=int, default=10000000, help='Classification only. Smaller caps are execution checks.')
    a = p.parse_args()
    if not __debug__ or a.max_iter<1:
        p.error('Use normal Python mode and a positive iteration cap.')
    if a.max_iter!=10000000 and a.task!='classification':
        p.error('Only the classification task accepts a reduced cap.')
    root = a.output.resolve()
    if root.exists() or root.is_relative_to(HERE/'code'):
        p.error('Choose a new output directory outside code/.')
    for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
        os.environ[key]='1'
    root.mkdir(parents=True)
    shutil.copytree(HERE/'code',root/'code',ignore=shutil.ignore_patterns('__pycache__'))
    results=root/'results'
    results.mkdir()
    (root/'data').mkdir()
    if a.task in ['data','classification','full']:
        prepare(root/'data', a.data_dir)
    if a.task=='data':return
    sys.path.insert(0,str(root/'code'))
    def call(file, *args):
        subprocess.run([sys.executable,'code/'+file+'.py',*args],cwd=root,check=True)
    import numpy as np, pandas as pd
    from threadpoolctl import threadpool_limits
    import run_experiments as e
    import run_revision22 as ex
    with threadpool_limits(limits=1):
        if a.task in ['path','simulations','full']:
            ex.network((40,80) if a.task=='full' else (40,))
            call('audit_estimator_budget38','--generate')
            call('audit_estimator_budget38')
            call('path61','--output','results/path61')
            call('check_estimator_geometry35','--output','results/estimator_geometry35.json')
        if a.task=='simulations':
            import run_quantization56 as q
            q.OUT.mkdir()
            q.simulations()
            q.historical()
            df=pd.DataFrame(q.ROWS)
            assert len(df)==520
            df.to_csv(q.OUT/'metrics.csv',index=False)
            df.groupby(['group','c','bits','method'],dropna=False).mean(numeric_only=True).to_csv(q.OUT/'summary.csv')
            call('slack60','--output','results/slack60')
        if a.task in ['classification','full']:
            from run_revision30_classification import save_fit
            np.random.seed(0)
            e.CLASSIFICATION_MAX_ITER_OVERRIDE=a.max_iter
            e.CLASSIFICATION_TOLERANCE_OVERRIDE=5e-4
            e.CLASSIFICATION_OBJECTIVE_TOLERANCE=1e-3
            e.CLASSIFICATION_CACHE_ENABLED=True
            e.run_simulations(True)
            e.CLASSIFICATION_CONTEXT='digital_twin'
            _,fit=e.run_digital_twin()
            save_fit('digital_twin',fit)
            e.CLASSIFICATION_CONTEXT='ai4i_real'
            _,fit,_=e.run_real_ai4i_application()
            save_fit('ai4i_real',fit)
            pd.DataFrame(e.CLASSIFICATION_PREDICTION_ROWS).to_csv(results/'classification_test_predictions.csv.gz',index=False)
            audit=pd.DataFrame(e.CLASSIFICATION_AUDIT_ROWS)
            audit.to_csv(results/'classification_step_audit.csv',index=False)
            unique=audit.drop_duplicates('solve_id')
            assert unique.strict_condition_satisfied.all()
            print('Distinct solves:',len(unique),'meeting all targets:',int(unique.converged_all_three.sum()),flush=True)
            if a.max_iter!=10000000:print('Reduced cap: execution check only.')
        if a.task=='full':
            call('run_revision22','--mode','leukemia')
            call('run_revision22','--mode','refine')
            call('run_quantization56')
            call('audit_quantization56')
            call('run_input_rounding57')
            call('slack60','--output','results/slack60')
        if a.task=='timing':
            e.run_partition_test()
            for f in [e.run_microbenchmark,e.run_distributed_benchmark,e.run_solver_comparison,
                      e.run_alternative_solver_comparison,e.run_scale_benchmark]:
                f(True)
    print('Output:',results)

if __name__=='__main__':main()

