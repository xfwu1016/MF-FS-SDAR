#!/usr/bin/env python3
"""Reproduce the Revision27 principal classification experiments with safe steps.

All data seeds, sample sizes, splits, tuning grids and selection rules are inherited
from run_experiments.py. Safe steps and a common training-only accuracy budget
are used. Iteration-cap cases remain in every result table. AI4I remains exploratory
because its grid had already been enlarged after earlier test evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import threadpoolctl
from threadpoolctl import threadpool_limits, threadpool_info

import run_experiments as e


def save_state(label, fit):
    np.savez_compressed(e.RESULTS/f"revision27_{label}_fit.npz",**{
        key:np.asarray(value) for key,value in fit.items()
        if key in {"D","beta","m1","m2","S1","S2","hD","hB","etaD","etaB","muD","muB","safe_LD","safe_LB","lamD","lamB","audit_fit_id"}
    })


def save_predictions():
    p=pd.DataFrame(e.CLASSIFICATION_PREDICTION_ROWS)
    if not p.empty:
        p.to_csv(e.RESULTS/"classification_test_predictions.csv.gz",index=False,compression="gzip")


def save_fig(fig,name):
    fig.savefig(e.FIGURES/f"{name}.pdf")
    fig.savefig(e.FIGURES/f"{name}.png",dpi=300)
    plt.close(fig)


def render(gsum,csum,application,fit,real_application):
    plt.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"font.size":10})
    fig,ax=plt.subplots(figsize=(7.4,4.2),layout="constrained")
    for method,marker in zip(["MF-FS-SDAR","QDA","RBF-SVM","LDA","Logistic"],["o","s","^","D","v"]):
        sub=csum[csum.method==method].sort_values("p")
        ax.plot(sub.p,sub.mean_balanced_accuracy,marker=marker,label=method)
    ax.set(xlabel="Dimension p",ylabel="Mean balanced accuracy",ylim=(.45,.88))
    ax.legend(ncol=2,frameon=False);ax.grid(alpha=.25)
    save_fig(fig,"covariance_only_performance")
    fig,ax=plt.subplots(figsize=(9,4.2),layout="constrained")
    ordered=application.sort_values("balanced_accuracy",ascending=False)
    ax.bar(ordered.method,ordered.balanced_accuracy)
    ax.set(ylabel="Balanced accuracy",ylim=(0,1))
    ax.tick_params(axis="x",rotation=25)
    save_fig(fig,"digital_twin_balanced_accuracy")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,column,label in [(axes[0],"balanced_accuracy","Balanced accuracy"),(axes[1],"pr_auc","Average precision (AP)")]:
        ordered=real_application.sort_values(column,ascending=False)
        ax.bar(ordered.method,ordered[column]);ax.set(ylabel=label,ylim=(0,1))
        ax.tick_params(axis="x",rotation=55,labelsize=8);ax.grid(axis="y",alpha=.25)
    fig.suptitle("Released UCI AI4I benchmark: exploratory comparison",fontsize=11)
    save_fig(fig,"ai4i_real_application_performance")
    hD=pd.DataFrame(fit["hD"],columns=["iteration","step","feasibility","l1_norm"])
    hB=pd.DataFrame(fit["hB"],columns=["iteration","step","feasibility","l1_norm"])
    fig,ax=plt.subplots(figsize=(7,4.2),layout="constrained")
    ax.semilogy(hD.iteration,np.maximum(hD.step,1e-12),label="matrix step")
    ax.semilogy(hB.iteration,np.maximum(hB.step,1e-12),label="vector step",linestyle="--")
    ax.set(xlabel="Iteration",ylabel="Euclidean successive-iterate residual")
    ax.legend(frameon=False);ax.grid(alpha=.25)
    save_fig(fig,"convergence")
    fig,ax=plt.subplots(figsize=(5.2,4.5),layout="constrained")
    bound=max(float(np.max(np.abs(fit["D"]))),1e-12)
    im=ax.imshow(fit["D"],interpolation="nearest",cmap="RdBu_r",vmin=-bound,vmax=bound)
    ax.set(xlabel="Feature index",ylabel="Feature index",title="Estimated differential precision graph")
    fig.colorbar(im,ax=ax,shrink=.8)
    save_fig(fig,"digital_twin_D_heatmap")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["all","simulations","digital","ai4i","render"],default="all")
    parser.add_argument("--max-iter",type=int,default=20000)
    parser.add_argument("--tolerance",type=float,default=5e-4)
    parser.add_argument("--no-cache",action="store_true")
    args=parser.parse_args()
    # The released-data SVC had no explicit probability-calibration seed in the
    # archived script. Fix NumPy's global generator for a reproducible rerun.
    # Data/split/generator seeds and model/tuning hyperparameters are unchanged.
    np.random.seed(0)
    e.CLASSIFICATION_MAX_ITER_OVERRIDE=args.max_iter
    e.CLASSIFICATION_TOLERANCE_OVERRIDE=args.tolerance
    e.CLASSIFICATION_OBJECTIVE_TOLERANCE=1e-3
    e.CLASSIFICATION_CACHE_ENABLED=not args.no_cache
    started=time.perf_counter()
    metadata={"revision":"27","python":sys.version,"platform":platform.platform(),
        "versions":{m.__name__:m.__version__ for m in [np,pd,scipy,sklearn,matplotlib,threadpoolctl]},
        "step_policy":"Lbar_D=||S1||2||S2||2; Lbar_beta=||S2||2; mu_j=1/Lbar_j; eta_j=1.01 Lbar_j",
        "iteration_cap":args.max_iter,"stopping_tolerance":args.tolerance,"test_based_parameter_selection":False,
        "normalised_objective_difference_tolerance":1e-3,
        "stopping_rule":"Euclidean successive step <5e-4 AND excess feasibility violation <5e-4 AND normalised primal-dual objective difference <=1e-3",
        "numerical_budget_basis":"Uniform increase to 20000 after training-only stopping diagnostics showed the original 1500/1800/2000 budgets insufficient; no test scores informed the budget.",
        "independent_task_cache":not args.no_cache,
        "cache_key":"task, SHA256 of both training arrays and their shapes, lambda, mu, eta, cap, step/feasibility tolerance, objective-difference tolerance",
        "training_seconds_definition":"sum of the recorded computation times of the selected unique D and beta solves; cache lookup time is not reported as model training time; hardware/load dependent",
        "ai4i_comparison_status":"exploratory: historical grid expansion followed preliminary test evaluation",
        "global_numpy_seed_for_previously_unseeded_calibration":0,
        "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(e.__file__)]}}
    with threadpool_limits(limits=1):
        metadata["threadpools_during_fit"]=threadpool_info()
        if args.mode in {"all","simulations"}:
            print("Starting full 36 general +24 covariance Monte Carlo fits",flush=True)
            gsum,csum=e.run_simulations(True)
            save_predictions()
            print("Monte Carlo complete",time.perf_counter()-started,flush=True)
        if args.mode in {"all","digital"}:
            e.CLASSIFICATION_CONTEXT="digital_twin"
            print("Starting AI4I-inspired 4x5 validation grid",flush=True)
            application,fit=e.run_digital_twin();save_state("digital_twin",fit);save_predictions()
            print("Synthetic application complete",time.perf_counter()-started,flush=True)
        if args.mode in {"all","ai4i"}:
            e.CLASSIFICATION_CONTEXT="ai4i_real"
            print("Starting released AI4I 11x9 validation grid",flush=True)
            real_application,real_fit,tuning=e.run_real_ai4i_application()
            save_state("ai4i_real",real_fit);save_predictions()
            print("Released AI4I complete",time.perf_counter()-started,flush=True)
        if args.mode in {"all","render"}:
            if args.mode=="render":
                gsum=pd.read_csv(e.RESULTS/"simulation_general_summary.csv")
                csum=pd.read_csv(e.RESULTS/"simulation_covariance_only_summary.csv")
                application=pd.read_csv(e.RESULTS/"digital_twin_results.csv")
                real_application=pd.read_csv(e.RESULTS/"ai4i_real_results.csv")
                fit=dict(np.load(e.RESULTS/"revision27_digital_twin_fit.npz"))
            render(gsum,csum,application,fit,real_application)
    audit=pd.read_csv(e.RESULTS/"classification_step_audit.csv")
    metadata["elapsed_seconds"]=time.perf_counter()-started
    metadata["audit_rows"]=len(audit)
    metadata["all_strict_condition_satisfied"]=bool(audit.strict_condition_satisfied.all())
    metadata["unique_subproblem_solves"]=int((~audit.reused_identical_subproblem).sum())
    metadata["counts_by_stage_task"]=audit.assign(experiment=audit.stage.str.split("/").str[0]).groupby(["experiment","task"]).agg(runs=("fit_id","size"),cap_cases=("reached_iteration_cap","sum"),stopping_targets_met=("converged_all_three","sum"),step_and_feasibility_met=("converged_step_feasibility","sum"),objective_targets_met=("satisfies_feasibility_and_objective_targets","sum")).reset_index().to_dict("records")
    (e.RESULTS/"classification_environment.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(json.dumps(metadata["counts_by_stage_task"],indent=2),flush=True)
    print("Completed",metadata["elapsed_seconds"],flush=True)


if __name__=="__main__":main()
