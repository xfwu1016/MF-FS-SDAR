# Revision27 rerun protocol

This revision addresses the decision letter supplied on 5 December 2026.
The scientific target, data files, class labels, random seeds, sample sizes,
splits, tuning grids and selection rules are inherited from Revision26.
Previously inspected test outcomes do not constitute a new independent validation.
The expanded released-AI4I comparison remains exploratory.

## Principal classification fits

For the matrix task use Lbar_D = ||S1||_2 ||S2||_2 and for the vector task
Lbar_beta = ||S2||_2. For a positive bound use mu_j=1/Lbar_j and
eta_j=1.01 Lbar_j, with a positive floor for a zero operator. The strict
condition has margin at least eta_j-mu_j Lbar_j^2 > 0. All fits use this
analytic bound rather than an unguarded power estimate. A pilot retains the
original finite budgets to isolate the step-policy change. The formal rerun
uses a uniform 20,000-step cap selected from training-side numerical diagnostics,
and stops only when step and feasibility are each below 5e-4 and the normalised
objective difference is at most 1e-3. Record all capped cases. Previously
unspecified support-vector probability-calibration randomness is fixed with
global NumPy seed zero; this does not change the dataset-generation seeds.
The logged objective diagnostic for an infeasible primal point is called an
objective difference, not a certified primal-dual gap or statistical certificate.

Run the 36 general and 24 covariance-only fits, the original 20 synthetic
validation pairs, the 99 released-AI4I pairs and the selected released-AI4I
refit. Write both-task audit rows for all 180 fits. Save all test scores,
predictions, selected fits, convergence histories and environment metadata.
The recorded classification fit durations are operational logs; controlled
performance comparisons use the separately run timing program below.

## Additional experiments

The leukemia/network protocol in revision22_protocol.md is retained. Its
PPA already uses the safe normalized policy. Rerun it with the current
environment, log every PPA fit, and retain the 20,000-iteration primary and
200,000-iteration fixed-selection accuracy follow-up. No retuning on test
outcomes is permitted. The extra audit fields do not alter its stopping rule.

## Controlled timings

Run the timing program after all classification calculations have ended.
Record the actual machine/software/BLAS environment and all repetitions.
Use one BLAS thread per worker and three independent timing repetitions.
Full workloads: shared p=700, five steps; process p=420, twenty steps;
scale p=100,200,400,600,700, five steps. Include same-operator representation
and PPA/PDHG comparisons. For process runs the timer includes pool startup,
data transfer, iteration work and shutdown for every K, including K=1.
The compute/noncompute breakdown is taken from the repetition whose total
time is the median; the components therefore add to that same total.
Noncompute is a remainder, not measured network communication.

All timing summaries, figures, manuscript and supplement tables must derive
from the same raw CSVs. Old cross-machine timing claims are superseded.
No multi-node cluster experiment is represented by this protocol.

## Release

Generate shared LaTeX table fragments from CSVs. Reconcile every numerical
narrative, abstract/conclusion claim and response with those outputs.
Preserve author names, order, affiliations, corresponding author, equal
contribution and supplied CRediT assignments. Regenerate clean and marked
manuscripts, supplement and point-by-point response; inspect every page.
