# Revision30 pure-PPA long-run protocol

This follow-up addresses the19 principal problems that used external LP in
Revision28/29. It uses the same problem data, lambda, fixed safe mu and eta,
and all three original acceptance tests: Euclidean successive-step norm
<5e-4, positive Dantzig violation <5e-4, normalised primal-dual objective
difference <=1e-3. No LP, acceleration, averaging, adaptive parameter or
test-informed numerical setting is permitted.

All19 trajectories start from x=z=u=0. The old pre-LP full states were not
retained, and the LP-provided final predecessor is never a restart input.
The old accepted130 pure-PPA problems remain separately identified.

Stage1 runs all19 to acceptance or2,000,000 iterations. Every outcome is
retained. Any decision to extend unresolved tasks will use optimisation
diagnostics and observed computational cost only, apply the same added
budget to the whole unresolved set, and preserve the prior-stage endpoints
and reports. No classification test score is consulted before that decision.

The symmetric-domain product sym(S1 X S2) implements the same original
PPA operator on its invariant symmetric states. It is checked against the
full original operator. Each solve retains a real production zero-start
prefix, complete current/predecessor states, hashes and a checkpoint chain.
Checkpoints allow continuation of the same fixed-parameter trajectory;
resuming never substitutes an LP state. Independent verification recomputes
the original last update, feasibility and actual dual diagnostic. Unmet
budget-limited results are valid study outcomes, not verification failures.

Independent-problem concurrency is4 workers with one BLAS thread each in
Stage1. Per-problem accumulated trajectory times are operational logs,
not controlled speed benchmarks. Runtime includes diagnostics/checkpoint
work according to the manifest; validation and classification evaluation
are separate. Total batch elapsed time is not the sum of concurrent times.

After the numerical budget is fixed and all19 terminate, regenerate the
original complete classification protocol from the19 new pure-PPA states
and130 retained accepted pure-PPA states. Preserve data generation, features,
splits, random seeds, grids, validation-selection rules and test exposure
qualification. Selection may change because the numerical solutions change.
No current application prediction uses LP. Above-target PPA iterates remain
in both the audit and predictions with their finite-accuracy status visible.
The old LP-assisted results are historical comparisons, not convergence
evidence for the original PPA.

Synchronise actual results through manuscript, supplement, plots, response,
cover letter and submission metadata. Preserve author and funding/CRediT
information and the concise single editor response plus five Reviewer2
scientific replies. Report measured iteration and computational limits;
do not promise acceptance by the journal.
