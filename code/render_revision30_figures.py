"""Render current PPA predictions and honest finite-budget solver diagnostics.

No smoothing or point selection. Large trace artists are rasterised at 300dpi;
their complete original tabular histories remain in the numerical archive.
"""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_revision27_classification as base

ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results';F=ROOT/'figures'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    meta=json.loads((R/'classification_environment.json').read_text())
    assert str(meta['revision'])=='30' and not meta['LP_used_in_current_classification']
    a=pd.read_csv(R/'classification_step_audit.csv');assert not a.used_lp.any()
    fit=dict(np.load(R/'revision30_digital_twin_fit.npz'))
    app=pd.read_csv(R/'digital_twin_results.csv').replace({'method':{'MF-FS-SDAR':'SDAR (PPA)'}})
    real=pd.read_csv(R/'ai4i_real_results.csv').replace({'method':{'MF-FS-SDAR':'SDAR (PPA)'}})
    base.render(pd.read_csv(R/'simulation_general_summary.csv'),pd.read_csv(R/'simulation_covariance_only_summary.csv'),app,fit,real)
    plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.size':10,'savefig.dpi':300})
    fig,ax=plt.subplots(figsize=(7.2,4.2),layout='constrained');curves=[]
    for task,key,label,col,style in [('D','hD','Matrix','#0072B2','-'),('beta','hB','Vector','#A65E00','--')]:
        row=a[(a.fit_id==int(fit['audit_fit_id']))&(a.task==task)].iloc[0]
        h=np.asarray(fit[key]);assert h[-1,0]==row.iterations
        assert np.all(h[:,1]>=0)
        positive=h[:,0]>0
        status='all three met' if row.converged_all_three else 'guard reached, unmet'
        ax.plot(h[positive,0],h[positive,1],color=col,linestyle=style,
                label=f'{label}: {status}',rasterized=True)
        ax.scatter(h[-1,0],h[-1,1],color=col,marker='o' if row.converged_all_three else 'x',s=30,zorder=3)
        curves.append(pd.DataFrame({'task':task,'iteration':h[:,0],'step':h[:,1],'feasibility':h[:,2],'l1_norm':h[:,3]}))
    ax.set_xscale('log');ax.set_yscale('symlog',linthresh=1e-7)
    ax.axhline(5e-4,color='#555555',linestyle=':',linewidth=1,label='Step threshold only (5e-4)')
    # Norms are nonnegative; keep zero without the old linear-scale negative margin.
    ax.set_ylim(bottom=0)
    ax.set(xlabel='PPA iteration (log scale; iteration zero omitted)',ylabel='Euclidean successive-step norm')
    ax.legend(frameon=False,fontsize=9);ax.grid(alpha=.2)
    base.save_fig(fig,'convergence');pd.concat(curves,ignore_index=True).to_csv(R/'convergence_ppa_only.csv',index=False)
    # Every new problem is retained, including all guard-limited endpoints.
    u=pd.read_csv(R/'pure_ppa30/audit.csv').sort_values(['experiment','task','regularisation_constant']).reset_index(drop=True)
    assert len(u)==19
    labels=[f"{'Released' if q.experiment=='ai4i_real' else 'Synthetic'} {q.task}, c={q.regularisation_constant:g} [{'met' if q.converged_all_three else 'unmet'}]" for q in u.itertuples()]
    ratios=u[['step','feasibility','normalised_primal_dual_difference']].to_numpy()/np.array([5e-4,5e-4,1e-3])
    assert np.isfinite(ratios).all() and (ratios>=0).all()
    fig,ax=plt.subplots(figsize=(8.4,7.3),layout='constrained');ys=np.arange(19)
    for k,(label,marker,col) in enumerate([('Step / 5e-4','o','#0072B2'),('Feasibility / 5e-4','s','#A65E00'),('Objective difference / 1e-3','^','#007A5E')]):
        ax.scatter(ratios[:,k],ys+(k-1)*.16,label=label,marker=marker,s=28,color=col,zorder=3)
    ax.axvline(1,color='#555555',linestyle=':',linewidth=1.2,label='Threshold ratio = 1')
    ax.set_xscale('symlog',linthresh=.01,linscale=.7)
    right=max(1.5,float(ratios.max())*1.15)
    ticks=[v for v in [0,.01,.1,1,10,100,1000,10000] if v<=right]
    ax.set_xticks(ticks);ax.set_xticklabels([f'{v:g}' for v in ticks]);ax.set_xlim(-.003,right)
    ax.set_yticks(ys,labels);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    ax.set(xlabel='Terminal diagnostic / its original threshold (symlog; linear within 0.01)')
    ax.legend(frameon=False,fontsize=9,loc='lower right')
    base.save_fig(fig,'pure_ppa30_terminal_ratios')
    pd.DataFrame({'problem_id':u.problem_id,'label':labels,'step_ratio':ratios[:,0],'feasibility_ratio':ratios[:,1],'objective_ratio':ratios[:,2],'met':u.converged_all_three}).to_csv(R/'pure_ppa30/terminal_ratios.csv',index=False)
    inputs=['classification_step_audit.csv','pure_ppa30/audit.csv','revision30_digital_twin_fit.npz','digital_twin_results.csv','ai4i_real_results.csv']
    (R/'revision30_figure_provenance.json').write_text(json.dumps({'input_sha256':{n:sha(R/n) for n in inputs},'transformations':'No smoothing, omission of failed cases, or subsampling. Iteration zero omitted on log x axis. Symlog y/x axes retain zeros in a disclosed linear region. Full step traces rasterised at 300dpi within vector PDF. Terminal diagnostics divided by unchanged thresholds. Application bars start at zero.','current_application_label':'SDAR (PPA)','script_sha256':sha(Path(__file__))},indent=2),encoding='utf-8')
    print('Current pure-PPA figures and all19 terminal diagnostics rendered.')

if __name__=='__main__':main()
