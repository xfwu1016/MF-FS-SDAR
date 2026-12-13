"""Current numerical reproduction entry point. All reruns use a new isolated directory."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys
import pandas as pd
ROOT=Path(__file__).resolve().parent
def run(root,script,*args):
    subprocess.run([sys.executable,str(root/'code'/script),*args],cwd=root,check=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('task',choices=['verify','rounding','inputs','ppa','slack','path'])
    p.add_argument('--output',type=Path);p.add_argument('--max-iter',type=int,default=300);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if not (ROOT/'MANIFEST.sha256').is_file() or not (ROOT/'results/classification_step_audit.csv').is_file():
        p.error('Extract the supplementary file SDAR_Numerical.zip beside reproduce.py. See README.md for the directory layout.')
    if not __debug__:
        p.error('Run without Python optimisation so numerical assertions remain active.')
    if a.task=='verify':run(ROOT,'verify_github57.py');return
    if a.output is None:p.error('--output must name a new directory')
    destination=a.output.resolve()
    if destination.exists():p.error('output already exists; choose a new directory')
    if ROOT.is_relative_to(destination):p.error('output cannot contain the release')
    if a.task=='path':
        run(ROOT,'path61.py','--output',str(destination))
        return
    if a.task=='slack':
        run(ROOT,'slack60.py','--output',str(destination))
        return
    destination.mkdir(parents=True)
    target=destination/'experiment';target.mkdir()
    for folder in ['code','data','results','frozen_inputs']:
        shutil.copytree(ROOT/folder,target/folder)
    if a.task=='ppa':
        # Retain the release states separately; begin the nineteen trajectories from zero.
        shutil.move(target/'results/pure_ppa30',destination/'reference_pure_ppa30')
        run(target,'prepare_pure_ppa30_inputs.py')
        ledger=json.loads((destination/'reference_pure_ppa30/budget_protocol.json').read_text())
        ledger['stage_history']=[];ledger['numerical_run_complete']=False
        ledger.pop('latest_completed_iteration_cap',None)
        (target/'results/pure_ppa30').mkdir()
        (target/'results/pure_ppa30/budget_protocol.json').write_text(json.dumps(ledger,indent=2),encoding='utf-8')
        run(target,'run_pure_ppa30.py','--max-iter',str(a.max_iter),'--workers',str(a.workers))
        print('Fresh PPA run completed. A 300-step smoke run is not an attainment experiment. See README for staged long runs.');return
    folder='quantization56' if a.task=='rounding' else 'input_rounding57'
    reference=destination/'reference';shutil.move(target/'results'/folder,reference)
    if a.task=='rounding':
        run(target,'run_quantization56.py');run(target,'audit_quantization56.py')
        names=['audited_metrics.csv','audited_summary.csv','audited_pairs.csv']
    else:
        run(target,'run_input_rounding57.py');names=['metrics.csv','summary.csv','descriptive_product_precision.csv']
    for name in names:
        pd.testing.assert_frame_equal(pd.read_csv(reference/name),pd.read_csv(target/'results'/folder/name),
            check_exact=False,rtol=1e-7,atol=1e-9)
    print('All reproduced scientific metrics agree with the released reference within stated numerical tolerance. Runtime is not required to match.')
if __name__=='__main__':main()
