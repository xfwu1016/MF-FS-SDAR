#!/usr/bin/env python3
"""Revision27 single-host timing measurements with raw repetitions.

Run only when no other research computation is running on the host.  All
reported times are measured here; no time is copied from earlier revisions.
This keeps the original split implementation, including centrally formed full
products in the threaded path and repeated full products in the process path.
It is not a benchmark of an optimally associated block implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

import run_experiments as ex

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
REPEATS = 3


def safe_step(S1, S2):
    upper = float(np.linalg.norm(S1, 2) * np.linalg.norm(S2, 2))
    eta = 1.01 * upper * upper if upper > 0 else 1e-3
    return upper, eta


def median_run(rows, key="seconds"):
    """Three repetitions: return the observed run having the median total."""
    return sorted(rows, key=lambda r: r[key])[len(rows) // 2]


def write_csv(rows, filename):
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / filename, index=False, float_format="%.17g")
    return frame


def process_run(S1, S2, B, lam, K, eta, iterations):
    """End-to-end run; startup, transfers and pool shutdown are inside total.

    Worker computation is the sum over iterations of the maximum measured
    worker kernel time. The remainder is total minus that sum. It includes
    startup/shutdown, serialisation, scheduling and coordinator work and is not
    an isolated measure of network or communication time.
    """
    t0 = time.perf_counter()
    p = S1.shape[0]
    blocks = ex.split_indices(p, K, seed=K)
    D_blocks = [np.zeros((p, len(J))) for J in blocks]
    D, Z, U = (np.zeros((p, p)) for _ in range(3))
    r_prev = ex.op_L(D, S1, S2) - Z - B
    compute = 0.0
    with ProcessPoolExecutor(max_workers=K, initializer=ex._distributed_worker_init,
                             initargs=(S1, S2)) as pool:
        for _ in range(iterations):
            payloads = [(Db, J, U, eta) for Db, J in zip(D_blocks, blocks)]
            outputs = list(pool.map(ex._distributed_block_step, payloads))
            compute += max(o[2] for o in outputs)
            Dn_blocks = [o[0] for o in outputs]
            LD = np.add.reduce([o[1] for o in outputs])
            Zn = ex.proj_inf(Z - U, lam)
            r = LD - Zn - B
            Un = U - 0.5 * (2.0 * r - r_prev)
            Dn = np.zeros((p, p))
            for Db, J in zip(Dn_blocks, blocks):
                Dn[:, J] = Db
            D_blocks, D, Z, U, r_prev = Dn_blocks, Dn, Zn, Un, r
    total = time.perf_counter() - t0
    return D, {"seconds": total, "worker_compute_seconds": compute,
               "noncompute_seconds": total - compute}


def run_parallel_timings():
    raw_shared, raw_process, raw_scale = [], [], []
    shared_summary, process_summary, scale_summary = [], [], []

    p = 40
    X1, X2 = ex.sample_data(180, 180, ex.make_model(p, 123), 321)
    S1 = np.cov(X1, rowvar=False, bias=True)
    S2 = np.cov(X2, rowvar=False, bias=True)
    B, lam = S1-S2, 2.0*math.sqrt(math.log(p)/180)
    upper, eta = safe_step(S1, S2)
    reference, _, _ = ex.matrix_ppa(S1,S2,B,lam,mu=1.0,eta=eta,max_iter=300,tol=0.0)
    partition=[]
    for K in (1,2,4,5,8):
        D,_=ex.matrix_ppa_split(S1,S2,B,lam,mu=1.0,K=K,eta=eta,max_iter=300,tol=0,seed=K,parallel=False)
        partition.append({"K":K,"max_abs_difference":float(np.max(np.abs(D-reference))),
                          "p":p,"iterations":300,"operator_norm_upper_bound":upper,
                          "mu":1.0,"eta":eta,"step_margin":eta-upper*upper})
    write_csv(partition,"partition_insensitivity.csv")
    print("safe-step partition check completed",flush=True)

    p, iterations = 700, 5
    S1, S2 = ex.random_spd(p, 1), ex.random_spd(p, 2)
    B, lam = S1 - S2, 0.05
    upper, eta = safe_step(S1, S2)
    reference, _ = ex.matrix_ppa_split(S1, S2, B, lam, mu=1.0, K=1, eta=eta,
                                     max_iter=iterations, tol=0, seed=1, parallel=False)
    for K in (1, 2, 4, 8):
        ex.matrix_ppa_split(S1, S2, B, lam, mu=1.0, K=K, eta=eta, max_iter=1,
                            tol=0, seed=K, parallel=K > 1)
    for rep in range(REPEATS):
        order = (1, 2, 4, 8) if rep % 2 == 0 else (8, 4, 2, 1)
        for K in order:
            t0 = time.perf_counter()
            D, _ = ex.matrix_ppa_split(S1, S2, B, lam, mu=1.0, K=K, eta=eta,
                                     max_iter=iterations, tol=0, seed=K, parallel=K > 1)
            raw_shared.append({"replicate": rep + 1, "K": K, "p": p,
                               "iterations": iterations, "seconds": time.perf_counter() - t0,
                               "operator_norm_upper_bound": upper, "mu": 1.0, "eta": eta,
                               "step_margin": eta - upper * upper,
                               "max_abs_difference_from_K1": float(np.max(np.abs(D - reference)))})
    for K in (1, 2, 4, 8):
        runs = [r for r in raw_shared if r["K"] == K]
        shared_summary.append({"K": K, "p": p, "iterations": iterations,
                               "repetitions": REPEATS,
                               "median_seconds": median_run(runs)["seconds"],
                               "sd_seconds": float(np.std([r["seconds"] for r in runs], ddof=1)),
                               "min_seconds": min(r["seconds"] for r in runs),
                               "max_seconds": max(r["seconds"] for r in runs),
                               "max_abs_difference_from_K1": max(r["max_abs_difference_from_K1"] for r in runs)})
    baseline = shared_summary[0]["median_seconds"]
    for row in shared_summary:
        row["speedup"] = baseline / row["median_seconds"]
        row["parallel_efficiency"] = row["speedup"] / row["K"]
    write_csv(raw_shared, "shared_memory_microbenchmark_raw.csv")
    write_csv(shared_summary, "shared_memory_microbenchmark.csv")
    print("shared-memory measurements completed", flush=True)

    p, iterations = 420, 20
    S1, S2 = ex.random_spd(p, 11), ex.random_spd(p, 12)
    B, lam = S1 - S2, 0.01
    upper, eta = safe_step(S1, S2)
    reference, _ = ex.matrix_ppa_split(S1, S2, B, lam, mu=1.0, K=1, eta=eta,
                                     max_iter=iterations, tol=0, seed=1, parallel=False)
    # Pool setup is part of every measured run; no persistent warm worker pool.
    for rep in range(REPEATS):
        order = (1, 2, 4) if rep % 2 == 0 else (4, 2, 1)
        for K in order:
            D, row = process_run(S1, S2, B, lam, K, eta, iterations)
            row.update({"replicate": rep + 1, "K": K, "p": p, "iterations": iterations,
                        "operator_norm_upper_bound": upper, "mu": 1.0, "eta": eta,
                        "step_margin": eta - upper * upper,
                        "max_abs_difference_from_K1": float(np.max(np.abs(D - reference)))})
            raw_process.append(row)
    for K in (1, 2, 4):
        runs = [r for r in raw_process if r["K"] == K]
        selected = median_run(runs)
        process_summary.append({"K": K, "p": p, "iterations": iterations,
                                "repetitions": REPEATS, "median_seconds": selected["seconds"],
                                "compute_seconds_at_median_total": selected["worker_compute_seconds"],
                                "noncompute_seconds_at_median_total": selected["noncompute_seconds"],
                                "median_total_replicate": selected["replicate"],
                                # Legacy keys retained for old plotting readers. Both
                                # refer to the SAME median-total run, not separate medians.
                                "median_worker_compute_seconds": selected["worker_compute_seconds"],
                                "median_communication_aggregation_seconds": selected["noncompute_seconds"],
                                "sd_seconds": float(np.std([r["seconds"] for r in runs], ddof=1)),
                                "min_seconds": min(r["seconds"] for r in runs),
                                "max_seconds": max(r["seconds"] for r in runs),
                                "max_abs_difference_from_K1": max(r["max_abs_difference_from_K1"] for r in runs),
                                "execution_mode": "single-host process-based emulation; startup and shutdown included"})
    baseline = process_summary[0]["median_seconds"]
    for row in process_summary:
        row["speedup"] = baseline / row["median_seconds"]
        row["parallel_efficiency"] = row["speedup"] / row["K"]
        assert abs(row["compute_seconds_at_median_total"] + row["noncompute_seconds_at_median_total"] - row["median_seconds"]) < 1e-12
    write_csv(raw_process, "distributed_process_benchmark_raw.csv")
    write_csv(process_summary, "distributed_process_benchmark.csv")
    print("process measurements completed", flush=True)

    iterations = 5
    for p in (100, 200, 400, 600, 700):
        S1, S2 = ex.random_spd(p, 3100 + p), ex.random_spd(p, 3200 + p)
        B, lam = S1 - S2, 0.05
        upper, eta = safe_step(S1, S2)
        reference, _ = ex.matrix_ppa_split(S1, S2, B, lam, mu=1.0, K=1, eta=eta,
                                         max_iter=iterations, tol=0, seed=1, parallel=False)
        for K in (1, 4):
            ex.matrix_ppa_split(S1, S2, B, lam, mu=1.0, K=K, eta=eta, max_iter=1,
                                tol=0, seed=K, parallel=K > 1)
        for rep in range(REPEATS):
            for K in ((1, 4) if rep % 2 == 0 else (4, 1)):
                t0 = time.perf_counter()
                D, _ = ex.matrix_ppa_split(S1, S2, B, lam, mu=1.0, K=K, eta=eta,
                                         max_iter=iterations, tol=0, seed=K, parallel=K > 1)
                raw_scale.append({"replicate": rep + 1, "p": p, "K": K,
                                  "iterations": iterations, "seconds": time.perf_counter() - t0,
                                  "operator_norm_upper_bound": upper, "mu": 1.0, "eta": eta,
                                  "step_margin": eta - upper * upper,
                                  "max_abs_difference_from_K1": float(np.max(np.abs(D - reference)))})
        for K in (1, 4):
            runs = [r for r in raw_scale if r["p"] == p and r["K"] == K]
            scale_summary.append({"p": p, "K": K, "iterations": iterations,
                                  "repetitions": REPEATS, "runtime_seconds": median_run(runs)["seconds"],
                                  "sd_seconds": float(np.std([r["seconds"] for r in runs], ddof=1)),
                                  "max_abs_difference_from_K1": max(r["max_abs_difference_from_K1"] for r in runs),
                                  **ex._memory_accounting(p, K)})
    write_csv(raw_scale, "scale_benchmark_raw.csv")
    write_csv(scale_summary, "scale_benchmark.csv")
    print("scale measurements completed", flush=True)


def representation_run(S1, S2, B, lam, eta, method, iterations=10):
    """Same fixed iterations, steps and state diagnostics for representations."""
    t0 = time.perf_counter()
    p = len(S1)
    if method == "MF-FS-SDAR (K=4)":
        D, _ = ex.matrix_ppa_split(S1, S2, B, lam, mu=1.0, K=4, eta=eta,
                                 max_iter=iterations, tol=0, seed=4, parallel=True)
        return D, {"seconds": time.perf_counter() - t0, "kron_build_seconds": 0.0}
    build_seconds = 0.0
    if method == "Explicit Kronecker PPA":
        Kmat = 0.5 * (np.kron(S2, S1) + np.kron(S1, S2))
        build_seconds = time.perf_counter() - t0
        x, z, u = (np.zeros(p * p) for _ in range(3))
        b = B.reshape(-1, order="F")
        apply = lambda a: Kmat @ a
    else:
        x, z, u = (np.zeros((p, p)) for _ in range(3))
        b = B
        apply = lambda a: ex.op_L(a, S1, S2)
    r_prev = apply(x) - z - b
    for _ in range(iterations):
        xn = ex.soft(x + apply(u) / eta, 1.0 / eta)
        zn = ex.proj_inf(z - u, lam)
        r = apply(xn) - zn - b
        un = u - 0.5 * (2.0 * r - r_prev)
        # Match the split path's successive-state diagnostic work.
        _step = math.sqrt(float(np.sum((xn-x)**2) + np.sum((zn-z)**2) + np.sum((un-u)**2)))
        x, z, u, r_prev = xn, zn, un, r
    total = time.perf_counter() - t0
    return x.reshape((p, p), order="F"), {"seconds": total, "kron_build_seconds": build_seconds}


def accuracy_solver(S1, S2, B, lam, method, cap=100000):
    upper, eta = safe_step(S1, S2)
    tau = 0.99 / upper
    t0 = time.perf_counter()
    D, Z, U = (np.zeros(S1.shape) for _ in range(3))
    previous = ex.op_L(D, S1, S2) - Z - B
    for iteration in range(1, cap + 1):
        if method == "Matrix-free PPA":
            Dn = ex.soft(D + ex.op_L(U, S1, S2) / eta, 1.0 / eta)
            Zn = ex.proj_inf(Z - U, lam)
            residual = ex.op_L(Dn, S1, S2) - Zn - B
            Un = U - 0.5 * (2.0 * residual - previous)
            D, Z, U, previous = Dn, Zn, Un, residual
            V = -U
        else:
            Dn = ex.soft(D - tau * ex.op_L(U, S1, S2), tau)
            Q = U + tau * (ex.op_L(2.0 * Dn - D, S1, S2) - B)
            U = Q - tau * ex.proj_inf(Q / tau, lam)
            D = Dn
            V = U
        if iteration == 1 or iteration % 10 == 0 or iteration == cap:
            feasibility, gap, objective, dual = ex._dantzig_solver_diagnostics(D, V, S1, S2, B, lam)
            if feasibility <= 5e-4 and gap <= 1e-3:
                break
    elapsed = time.perf_counter() - t0
    return {"iterations": iteration, "seconds": elapsed, "feasibility": feasibility,
            "relative_primal_dual_difference": gap, "objective": objective,
            "dual_objective": dual, "converged": feasibility <= 5e-4 and gap <= 1e-3,
            "cap_hit": iteration == cap, "operator_norm_upper_bound": upper,
            "mu": 1.0 if method == "Matrix-free PPA" else np.nan,
            "eta": eta if method == "Matrix-free PPA" else np.nan,
            "tau": tau if method != "Matrix-free PPA" else np.nan,
            "sigma": tau if method != "Matrix-free PPA" else np.nan}


def run_solver_timings():
    representation_rows, representation_summary = [], []
    methods = ("Unsplit matrix-free PPA", "MF-FS-SDAR (K=4)", "Explicit Kronecker PPA")
    for p in (20, 40, 60, 80):
        S1, S2 = ex.random_spd(p, 2100+p), ex.random_spd(p, 2200+p)
        B, lam = S1-S2, 0.05
        upper, eta = safe_step(S1, S2)
        reference, _ = representation_run(S1, S2, B, lam, eta, methods[0])
        for method in methods:
            representation_run(S1, S2, B, lam, eta, method, iterations=1)
        for rep in range(REPEATS):
            for method in (methods if rep % 2 == 0 else methods[::-1]):
                D, row = representation_run(S1, S2, B, lam, eta, method)
                row.update({"p": p, "method": method, "replicate": rep+1, "iterations": 10,
                            "operator_norm_upper_bound": upper, "mu": 1.0, "eta": eta,
                            "step_margin": eta-upper*upper,
                            "max_abs_difference_from_unsplit": float(np.max(np.abs(D-reference)))})
                representation_rows.append(row)
        for method in methods:
            runs = [r for r in representation_rows if r["p"]==p and r["method"]==method]
            selected = median_run(runs)
            representation_summary.append({"p":p,"method":method,"iterations":10,"repetitions":REPEATS,
                                           "total_seconds":selected["seconds"],
                                           "kron_build_seconds":selected["kron_build_seconds"],
                                           "kron_solve_seconds":selected["seconds"]-selected["kron_build_seconds"],
                                           "max_abs_difference_from_unsplit":max(r["max_abs_difference_from_unsplit"] for r in runs),
                                           **ex._memory_accounting(p,4 if "K=4" in method else 1)})
    write_csv(representation_rows,"solver_comparison_raw.csv")
    write_csv(representation_summary,"solver_comparison.csv")
    print("representation measurements completed", flush=True)

    raw, summaries = [], []
    for p in (20,40,60,80):
        S1,S2=ex.random_spd(p,2100+p),ex.random_spd(p,2200+p)
        B,lam=S1-S2,0.05
        for method in ("Matrix-free PPA","Matrix-free PDHG"):
            accuracy_solver(S1,S2,B,lam,method,cap=20)
        for rep in range(REPEATS):
            order=("Matrix-free PPA","Matrix-free PDHG") if rep%2==0 else ("Matrix-free PDHG","Matrix-free PPA")
            for method in order:
                row=accuracy_solver(S1,S2,B,lam,method)
                row.update({"p":p,"method":method,"replicate":rep+1})
                raw.append(row)
        for method in ("Matrix-free PPA","Matrix-free PDHG"):
            runs=[r for r in raw if r["p"]==p and r["method"]==method]
            summaries.append({"p":p,"method":method,"repetitions":REPEATS,
                              "median_iterations":int(np.median([r["iterations"] for r in runs])),
                              "median_seconds":median_run(runs)["seconds"],
                              "max_feasibility_violation":max(r["feasibility"] for r in runs),
                              "max_relative_primal_dual_objective_difference":max(r["relative_primal_dual_difference"] for r in runs),
                              "median_primal_objective":float(np.median([r["objective"] for r in runs])),
                              "median_dual_objective":float(np.median([r["dual_objective"] for r in runs])),
                              "feasibility_tolerance":5e-4,"primal_dual_objective_difference_tolerance":1e-3,
                              "converged_repetitions":sum(r["converged"] for r in runs),
                              "cap_hit_repetitions":sum(r["cap_hit"] for r in runs)})
    write_csv(raw,"alternative_solver_comparison_raw.csv")
    write_csv(summaries,"alternative_solver_comparison.csv")
    print("PPA-PDHG measurements completed", flush=True)


def run_additional_fit_timings():
    """Retime frozen selected fits only, preserving outcomes and diagnostics.

    Network timing retains the original solver-internal interval; leukemia
    timing retains the original selected-model fit interval (both subproblems
    for MF-FS-SDAR and D-trace). Training preprocessing is outside these timers.
    No test file or test metric is used here.
    """
    import run_revision22 as add
    rows=[]
    network=pd.read_csv(RESULTS/"differential_network_raw.csv")
    for index,source in network.iterrows():
        p,rep,method=int(source.p),int(source.replicate),str(source.method)
        seed=add.SEED+rep
        X1,X2=ex.sample_data(100,100,ex.make_cov_only_model(p,seed),seed+100)
        S1,S2=[np.cov(x,rowvar=False,bias=True) for x in (X1,X2)]
        lam=float(source.c)*math.sqrt(math.log(p)/100)
        bound=float(np.linalg.norm(S1,2)*np.linalg.norm(S2,2))
        runs=[]
        for repeat in range(REPEATS):
            add.CONTEXT=f"retiming_network_p{p}_rep{rep}_{method}_{repeat+1}"
            if method=="MF-FS-SDAR":
                _,diag=add.ppa(lambda d:ex.op_L(d,S1,S2),S1-S2,lam,bound,cap=20000)
            else:
                _,diag=add.dtrace(S1,S2,lam,cap=20000)
            assert int(diag["iterations"])==int(source.iterations),(p,rep,method,diag,source.to_dict())
            for key in ("feasibility","relative_objective_difference","proximal_gradient_residual"):
                if key in diag and key in source and pd.notna(source[key]):
                    assert math.isclose(float(diag[key]),float(source[key]),rel_tol=1e-8,abs_tol=1e-11),(p,rep,method,key)
            row={"experiment":"differential_network","p":p,"dataset_replicate":rep,
                 "method":method,"c":float(source.c),"timing_replicate":repeat+1,
                 "seconds":float(diag["seconds"]),"iterations":int(diag["iterations"]),
                 "converged":bool(diag["converged"]),"interval":"solver-internal; bound calculation excluded"}
            runs.append(row);rows.append(row)
        network.loc[index,"seconds"]=median_run(runs)["seconds"]
    network.to_csv(RESULTS/"differential_network_raw.csv",index=False,float_format="%.17g")
    # Update only the timing summary; all recovery and diagnostic data stay intact.
    summary=pd.read_csv(RESULTS/"differential_network_summary.csv")
    means=network.groupby(["p","method"]).seconds.mean()
    for index,row in summary.iterrows():
        summary.loc[index,"seconds_mean"]=float(means.loc[(int(row.p),str(row.method))])
    summary.to_csv(RESULTS/"differential_network_summary.csv",index=False,float_format="%.17g")
    print("selected differential-network fits retimed",flush=True)

    X,labels=add.load_svmlight_file(str(ROOT/"data/leu.bz2"),n_features=7129)
    X=X.toarray();y=(labels>0).astype(int)
    Xt,_,_=add.preprocess(X,y,X)
    means,(S1,S2),n=add.summaries(Xt,y)
    scale=math.sqrt(math.log(Xt.shape[1])/n)
    selected=json.loads((RESULTS/"leukemia_selection_before_test.json").read_text(encoding="utf-8"))
    specifications=add.baseline_specs()
    table=pd.read_csv(RESULTS/"leukemia_test_results.csv")
    metadata=json.loads((RESULTS/"leukemia_metadata.json").read_text(encoding="utf-8"))
    for index,source in table.iterrows():
        method=str(source.method);choice=selected[method];runs=[]
        for repeat in range(REPEATS):
            add.CONTEXT=f"retiming_leukemia_{method}_{repeat+1}"
            if method in ("MF-FS-SDAR","D-trace"):
                cD,cB=json.loads(choice["key"])
                t0=time.perf_counter()
                if method=="MF-FS-SDAR":
                    _,dd=add.ppa(lambda d:ex.op_L(d,S1,S2),S1-S2,cD*scale,
                                 np.linalg.norm(S1,2)*np.linalg.norm(S2,2),cap=20000)
                else:
                    _,dd=add.dtrace(S1,S2,cD*scale,cap=20000)
                _,db=add.ppa(lambda b:S2@b,means[1]-means[0],cB*scale,np.linalg.norm(S2,2),cap=20000)
                seconds=time.perf_counter()-t0
                old=metadata["diagnostics"][method]
                assert dd["iterations"]==old["D"]["iterations"]
                assert db["iterations"]==old["beta"]["iterations"]
                for task,new in (("D",dd),("beta",db)):
                    for key in ("feasibility","relative_objective_difference","proximal_gradient_residual"):
                        if key in new and key in old[task]:
                            assert math.isclose(float(new[key]),float(old[task][key]),rel_tol=1e-8,abs_tol=1e-11),(method,task,key)
                row={"experiment":"leukemia","p":Xt.shape[1],"method":method,"timing_replicate":repeat+1,
                     "seconds":seconds,"matrix_seconds":float(dd["seconds"]),"vector_seconds":float(db["seconds"]),
                     "other_fit_seconds":seconds-float(dd["seconds"])-float(db["seconds"]),
                     "matrix_iterations":dd["iterations"],"vector_iterations":db["iterations"],
                     "matrix_converged":bool(dd["converged"]),"vector_converged":bool(db["converged"]),
                     "key":choice["key"],"interval":"both selected fits including their norm-bound calls; preprocessing excluded"}
            else:
                _,_,build=specifications[int(choice["key"])]
                t0=time.perf_counter();build().fit(Xt,y);seconds=time.perf_counter()-t0
                row={"experiment":"leukemia","p":Xt.shape[1],"method":method,
                     "timing_replicate":repeat+1,"seconds":seconds,"key":choice["key"],
                     "interval":"selected model.fit; preprocessing excluded"}
            rows.append(row);runs.append(row)
        representative=median_run(runs)
        table.loc[index,"fit_seconds"]=representative["seconds"]
        if method in ("MF-FS-SDAR","D-trace"):
            metadata["diagnostics"][method]["D"]["seconds"]=representative["matrix_seconds"]
            metadata["diagnostics"][method]["beta"]["seconds"]=representative["vector_seconds"]
            metadata["diagnostics"][method]["other_fit_seconds"]=representative["other_fit_seconds"]
            metadata["diagnostics"][method]["total_fit_seconds"]=representative["seconds"]
    table.to_csv(RESULTS/"leukemia_test_results.csv",index=False,float_format="%.17g")
    metadata["fit_timing_provenance"]={"source":"additional_fit_timing_raw.csv","repetitions":REPEATS,
                                       "selection":"observed repetition with median total elapsed time",
                                       "condition":"serial retiming in coordinated timing window; training selection frozen; no test data read",
                                       "numerical_outputs":"only seconds fields updated; diagnostic and prediction values retained"}
    (RESULTS/"leukemia_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    write_csv(rows,"additional_fit_timing_raw.csv")
    print("selected leukemia fits retimed",flush=True)


def make_figures():
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.family":"serif","font.size":10,"pdf.fonttype":42,
                         "ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    partition=pd.read_csv(RESULTS/"partition_insensitivity.csv")
    fig,ax=plt.subplots(figsize=(5.2,3.3),layout="constrained")
    ax.plot(partition.K,partition.max_abs_difference,"s-",color="#0072B2")
    ax.set(xlabel="Number of feature blocks (K)",ylabel="Maximum absolute iterate difference",
           xticks=partition.K)
    ax.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
    ax.set_ylim(0,max(1e-17,1.15*float(partition.max_abs_difference.max())))
    for ext in ("pdf","png"):
        fig.savefig(FIGURES/f"partition_insensitivity.{ext}",dpi=400,facecolor="white")
    plt.close(fig)
    shared=pd.read_csv(RESULTS/"shared_memory_microbenchmark.csv")
    fig,ax=plt.subplots(figsize=(5.2,3.3),layout="constrained")
    ax.plot(shared.K,shared.speedup,"o-",color="#0072B2",label="Measured")
    ax.axhline(1,color="0.5",linewidth=0.8,linestyle="--",label="One-worker reference")
    ax.set(xlabel="Feature blocks / worker threads (K)",ylabel="Elapsed-time speedup",xticks=shared.K)
    ax.set_ylim(0,max(1.05,float(shared.speedup.max())*1.12))
    ax.legend(frameon=False)
    for ext in ("pdf","png"):
        fig.savefig(FIGURES/f"shared_memory_speedup.{ext}",dpi=400,facecolor="white")
    plt.close(fig)

    process=pd.read_csv(RESULTS/"distributed_process_benchmark.csv")
    fig,ax=plt.subplots(figsize=(5.2,3.3),layout="constrained")
    x=np.arange(len(process))
    ax.bar(x,process.compute_seconds_at_median_total,color="#0072B2",label="Worker computation",hatch="//")
    ax.bar(x,process.noncompute_seconds_at_median_total,bottom=process.compute_seconds_at_median_total,
           color="#E69F00",label="Other elapsed time",hatch="..")
    ax.set(xticks=x,xticklabels=process.K,xlabel="Worker processes (one host)",ylabel="End-to-end elapsed time (s)")
    ax.legend(frameon=False)
    for ext in ("pdf","png"):
        fig.savefig(FIGURES/f"distributed_process_breakdown.{ext}",dpi=400,facecolor="white")
    plt.close(fig)


def environment_record():
    import importlib.metadata
    cpu="unknown";memory=None
    try:
        q=subprocess.run(["powershell","-NoProfile","-Command",
                          "$p=Get-CimInstance Win32_Processor; $c=Get-CimInstance Win32_ComputerSystem; "
                          "[pscustomobject]@{cpu=$p.Name;cores=$p.NumberOfCores;logical=$p.NumberOfLogicalProcessors;ram_bytes=$c.TotalPhysicalMemory}|ConvertTo-Json -Compress"],
                         check=True,capture_output=True,text=True)
        hardware=json.loads(q.stdout)
    except Exception as e:
        hardware={"cpu":platform.processor(),"logical":os.cpu_count(),"lookup_error":str(e)}
    return {"python":sys.version,"python_executable":sys.executable,"platform":platform.platform(),
            "hardware":hardware,"packages":{n:importlib.metadata.version(n) for n in
            ("numpy","scipy","pandas","scikit-learn","matplotlib","threadpoolctl")},
            "blas":threadpool_info()}


def check_implementations():
    """Small mathematical consistency check; these times are never reported."""
    S1,S2=ex.random_spd(5,101),ex.random_spd(5,102)
    B,lam=10.0*(S1-S2),0.01
    upper,eta=safe_step(S1,S2)
    assert eta>upper*upper
    reference,_=representation_run(S1,S2,B,lam,eta,"Unsplit matrix-free PPA",iterations=30)
    assert np.linalg.norm(reference)>0.1
    errors={}
    for method in ("MF-FS-SDAR (K=4)","Explicit Kronecker PPA"):
        result,_=representation_run(S1,S2,B,lam,eta,method,iterations=30)
        errors[method]=float(np.max(np.abs(result-reference)))
    for K in (1,2):
        result,components=process_run(S1,S2,B,lam,K,eta,iterations=30)
        errors[f"Process K={K}"]=float(np.max(np.abs(result-reference)))
        assert abs(components["worker_compute_seconds"]+components["noncompute_seconds"]-components["seconds"])<1e-12
    assert max(errors.values())<1e-13,errors
    print(json.dumps({"check":"small common-step iterate identities","reference_frobenius_norm":float(np.linalg.norm(reference)),"max_abs_errors":errors}),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("all","parallel","solvers","additional","figures","check"),default="all")
    args=parser.parse_args()
    RESULTS.mkdir(exist_ok=True);FIGURES.mkdir(exist_ok=True)
    start=datetime.now(timezone.utc).isoformat()
    with threadpool_limits(limits=1):
        if args.mode=="check":
            check_implementations()
            return
        env=environment_record()
        if args.mode in ("all","parallel"):
            run_parallel_timings()
        if args.mode in ("all","solvers"):
            run_solver_timings()
        if args.mode in ("all","additional"):
            run_additional_fit_timings()
        if args.mode in ("all","parallel","figures"):
            make_figures()
    metadata={"revision":27,"started_utc":start,"finished_utc":datetime.now(timezone.utc).isoformat(),
              "mode":args.mode,"environment":env,"repetitions":REPEATS,
              "mu":1.0,"matrix_eta_rule":"1.01 * (||S1||_2 ||S2||_2)^2; 1e-3 if operator is zero",
              "shared_and_scale":{"interval":"whole matrix_ppa_split call; allocation, initial residual, per-iteration thread-pool construction and diagnostics included; common safe-bound calculation excluded",
                                  "warmup":"one untimed matrix iteration for each workload and K",
                                  "workloads":{"shared":{"p":700,"iterations":5,"K":[1,2,4,8]},
                                               "scale":{"p":[100,200,400,600,700],"iterations":5,"K":[1,4]}},
                                  "baseline":"K=1 executes the same split routine through its serial branch"},
              "process":{"p":420,"iterations":20,"K":[1,2,4],
                         "interval":"end-to-end process_run including allocation, initial residual, worker start and covariance transfer, all iterations, pool shutdown; safe-bound calculation excluded",
                         "warmup":"no persistent process pool; fresh pool each repetition including K=1",
                         "components":"components belong to the SAME observed repetition having median total time; compute=sum of per-iteration maximum worker kernel times, other=total-compute",
                         "legacy_component_columns":"median_worker_compute_seconds and median_communication_aggregation_seconds are compatibility aliases for components at median total, not medians of independent components",
                         "other_includes":"startup, shutdown, scheduling, serialisation, data copies and coordinator operations; no measured network communication",
                         "scope":"single-host emulation; not a multi-node or network benchmark"},
              "representation":{"p":[20,40,60,80],"iterations":10,
                                "interval":"full call including explicit Kronecker build and common successive-state diagnostics; common safe-bound calculation excluded",
                                "warmup":"one untimed iteration per representation and p",
                                "note":"common eta across all representations; no eigendecomposition of Kronecker operator is required or timed"},
              "alternative_solvers":{"p":[20,40,60,80],"maximum_iterations":100000,
                                     "diagnostic_frequency":10,"feasibility_tolerance":5e-4,"objective_difference_tolerance":1e-3,
                                     "warmup":"20 untimed iterations per method and p",
                                     "interval":"allocation, iterations and common feasibility/objective diagnostics; common safe-bound calculation excluded"},
              "additional_selected_fits":{"source":"additional_fit_timing_raw.csv",
                                          "network":"20 selected fits, fixed p/replicate/c; median of 3 solver-internal elapsed times; no new parameter selection",
                                          "leukemia":"8 selected model fits; median of 3 original fit intervals; training preprocessing excluded; no test file read",
                                          "unchanged":"all non-time recovery metrics, predictive outcomes and numerical diagnostics"},
              "memory_and_payload":"analytical double-precision array accounting, not measured peak memory or network traffic",
              "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              (Path(__file__),ROOT/"code/run_experiments.py",ROOT/"code/run_revision22.py")}}
    name="revision27_timing_metadata.json" if args.mode in ("all","parallel") else "revision27_solver_timing_metadata.json"
    (RESULTS/name).write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    summary={}
    for name in ("shared_memory_microbenchmark","distributed_process_benchmark","scale_benchmark","solver_comparison","alternative_solver_comparison"):
        p=RESULTS/(name+".csv")
        if p.exists(): summary[name]=pd.read_csv(p).to_dict(orient="records")
    (RESULTS/"revision27_timing_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
