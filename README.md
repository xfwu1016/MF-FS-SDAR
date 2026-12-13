# MF-FS-SDAR

Reproduction code for *Matrix-Free Feature Splitting for Sparse Quadratic Discriminant Modelling* by Xiaofei Wu, Wanling Xie, Jingwen Tu and Rongmei Liang (AMMOD-D-26-03869).

## Getting the files

1. Download the [R66 source ZIP](https://github.com/xfwu1016/MF-FS-SDAR/archive/refs/tags/R66.zip) and unpack it in a short path. Alternatively, clone this repository at tag R66.
2. Obtain **SDAR_Numerical.zip** from the supplementary files for this manuscript. During review it is a separate attachment in the submission. If the attachment is missing, contact the corresponding author, Rongmei Liang, at the address on the title page.
3. Extract the numerical ZIP directly into the folder containing `reproduce.py`. Check that `MANIFEST.sha256`, `data/`, `results/`, `figures/` and `frozen_inputs/` are beside that script. Preserve file contents and line endings for the checksum test.

## Checking the experiments

Run from that folder with Python 3.12 in a fresh environment.

    python -m pip install -r requirements.txt
    python reproduce.py verify

Verification checks hashes and the recorded PPA endpoints for 149 problems. It distinguishes the 140 meeting all three stopping criteria from the nine reaching the iteration budget. It does not rerun the full trajectories or measure timings.

Each command below needs a new output directory. The path and slack checks use reference fits. The rounding commands recompute the reported metrics for rounding quadratic products and inputs, respectively.

    python reproduce.py path --output runs/path
    python reproduce.py slack --output runs/slack
    python reproduce.py rounding --output runs/rounding
    python reproduce.py inputs --output runs/inputs
    python reproduce.py ppa --max-iter 300 --workers 2 --output runs/ppa

The last command starts the 19 long-run problems from zero for a short execution test. For the full runs, follow the staged budgets in `results/pure_ppa30/budget_protocol.json` and the procedure in `code/revision30_protocol.md`. Run each subsequent stage from the same experiment directory. Historical numbers in script names identify experiments and preserve imports. Timings depend on the hardware and software environment.

## Standalone checks

The following checks work without the numerical supplement. The ring simulation uses Node.js 18 or later with no packages. Its network scenarios are hypothetical. The sample-factor check needs the Python dependencies above. Add `--timing` to the second command for a separate timing run.

    node AMM_R63_Ring_Simulation.js
    python code/benchmark_sample_factor38.py

## Public data sources

- [AI4I 2020 predictive maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- [Leukemia](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#leukemia)

