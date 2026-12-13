# MF-FS-SDAR

Reproduction code for *Matrix-Free Feature Splitting for Sparse Quadratic Discriminant Modelling* by Xiaofei Wu, Wanling Xie, Jingwen Tu and Rongmei Liang.

Download the [R67 code](https://github.com/xfwu1016/MF-FS-SDAR/archive/refs/tags/R67.zip), unzip it to a short path and run from the directory containing reproduce.py. Use Python 3.12 in a fresh environment. All computations start from seeds or public inputs. No numerical attachment is needed.

    python -m pip install -r requirements.txt

## Seeded experiments

Choose one command per new output directory. Each directory contains a copy of the computation scripts and a results folder. The simulations command includes the path calculation.

    python reproduce.py path --output runs/path
    python reproduce.py simulations --output runs/sim

- **path** regenerates the five 40-variable networks, tunes the two estimators, checks the reference solutions and recomputes the separate high-accuracy PPA comparison in Appendix G. See results/path61/path.csv. The LP is used only as a separate estimator reference.
- **simulations** adds 20 replications at three tolerances, quadratic-product rounding for the simulated and matched fits, and the 65 paired comparisons in Appendix F. See results/quantization56/metrics.csv and results/slack60/summary.csv.

From the directory containing the generated results folder (for example runs/path), the following commands reconstruct additional certificates.

    python code/audit_active_face39.py --generate
    python code/audit_active_face40.py --generate
    python code/audit_factor_accuracy39.py --generate
    python code/audit_primal_enclosure40.py --generate

## Public data and classification

The data command downloads and verifies the three files. Classification and full runs also do this automatically. For offline runs add --data-dir followed by a folder containing ai4i2020.csv, leu.bz2 and leu.t.bz2. The source files are [UCI AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) and [LIBSVM leukemia](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#leukemia).

    python reproduce.py data --output runs/public
    python reproduce.py classification --max-iter 10 --output runs/check --data-dir runs/public/data
    python reproduce.py classification --output runs/classification
    python reproduce.py full --output runs/full

The 10-step command checks execution only. Classification regenerates the principal simulations and two monitoring studies from zero with the original safe steps, three stopping tests and final cap of 10,000,000. Allow substantial time for the application grids. Identical subproblems are reused. Inspect results/classification_step_audit.csv by distinct solve_id. The reported run met all targets on 140 of 149 distinct problems. The other nine retained their finite estimates. A fresh run checks stopping at every iteration and thins the stored diagnostic history to limit memory use.

The full command includes classification, networks at both dimensions, leukemia and the rounding and slack analyses. Run it independently of the other commands. Original checkpoint chains, reference arrays and machine logs are outside this code release. The historical audit scripts in code/ document how stored states were checked and may require those records. Use reproduce.py for new runs. Floating-point implementations can affect last digits, stopping iterations, model selection and checks against published results.

## Timing and standalone checks

    python reproduce.py timing --output runs/timing
    python code/benchmark_sample_factor38.py
    node AMM_R63_Ring_Simulation.js

Measure timing separately on an idle machine. The sample-factor script accepts --timing. The ring simulation uses Node.js 18 or later without external packages and models hypothetical links on a single host. Timings are machine-dependent.

