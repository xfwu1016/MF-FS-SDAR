"""Endpoint audit for the exact low-rank-plus-ridge operator represented by binary64 factors.

The PPA iterates use binary32 factor products and binary64 stored states.
The independent check evaluates the original factor polynomial by exact
integer contractions at selected states and compares the three diagnostics.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from audit_feasibility35 import as_integer_array, upward, downward
from benchmark_sample_factor38 import Float32FactorOperator
from sample_factor38 import benchmark_instance, columns, ppa_step, diagnostics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'results' / 'factor_accuracy39'
CHECKPOINTS = (1, 10, 100, 300)
STRIDE = 100
CAP = 20000


@dataclass
class Dyadic:
    """All elements share a positive power-of-two denominator."""
    n: object
    d: int

    @classmethod
    def array(cls, values):
        n, d = as_integer_array(np.asarray(values))
        return cls(n, d)

    @classmethod
    def scalar(cls, value):
        n, d = float(value).as_integer_ratio()
        return cls(n, d)

    @property
    def T(self):
        return Dyadic(self.n.T, self.d)

    def __add__(self, other):
        d = max(self.d, other.d)
        return Dyadic(self.n * (d // self.d) + other.n * (d // other.d), d)

    def __sub__(self, other):
        return self + Dyadic(-other.n, other.d)

    def __mul__(self, other):
        return Dyadic(self.n * other.n, self.d * other.d)

    def __matmul__(self, other):
        return Dyadic(self.n @ other.n, self.d * other.d)

    def norm_inf(self):
        return Fraction(max(abs(x) for x in self.n.flat), self.d)

    def norm_l1(self):
        return Fraction(sum(abs(x) for x in self.n.flat), self.d)

    def total(self):
        return Fraction(sum(self.n.flat), self.d)


class ExactFactor:
    def __init__(self, first, second, alpha, gamma):
        self.f, self.g = Dyadic.array(first), Dyadic.array(second)
        self.a, self.c = Dyadic.scalar(alpha), Dyadic.scalar(gamma)

    def safe_margin(self, mu, eta):
        # Column Gram matrices are small, and these two simulated factors
        # have nearly orthogonal columns. Gershgorin bounds their spectra.
        product = Fraction(1)
        for scale, factor in [(self.a, self.f), (self.c, self.g)]:
            gram = factor.T @ factor
            maximum = max(sum(abs(q) for q in row) for row in gram.n)
            product *= Fraction(scale.n, scale.d) + Fraction(maximum, gram.d)
        margin = Fraction(eta) - Fraction(mu) * product**2
        return dict(operator_norm_upper_exact=str(product), safe_margin_exact=str(margin),
                    safe_margin_lower=downward(margin), strictly_positive=bool(margin>0))

    def action(self, x):
        """Symmetric exact action using factors and full state, no dense covariance."""
        if not np.array_equal(x.n, x.n.T):
            raise ValueError("The optimized formula requires an assembled symmetric state")
        df, dg = x @ self.f, x @ self.g
        h = self.f.T @ dg
        y = ((self.a * dg) + (self.f @ h)) @ self.g.T
        y = y + self.c * (df @ self.f.T)
        sym = y + y.T
        return self.a * self.c * x + Dyadic(sym.n, 2 * sym.d)


def exact_checks(exact, b, lam, state, previous, product, mixed_scale, approximate_v, original_diag):
    x, z, u = state
    dx, du = Dyadic.array(x), Dyadic.array(u)
    # Only the factor arrays, identity coefficients and stored b define the reference.
    ex, eu = exact.action(dx), exact.action(du)
    bq, lamq = Dyadic.array(b), Fraction(lam)
    rho = (ex - bq).norm_inf()
    violation = max(Fraction(0), rho - lamq)
    sigma = max(Fraction(1), eu.norm_inf())
    # Exact real scaled dual v=-u/sigma (ratio of exact integers).
    lower = ((du * bq).total() - lamq * du.norm_l1()) / sigma
    primal = dx.norm_l1()
    gap = abs(primal - lower) / max(Fraction(1), primal, abs(lower))
    step_squared = Fraction(0)
    for new, old in zip(state, previous):
        difference = Dyadic.array(new) - Dyadic.array(old)
        step_squared += (difference * difference).total()
    step_threshold = Fraction(5, 10000)
    gap_threshold = Fraction(1, 1000)
    met = [step_squared < step_threshold**2, violation < step_threshold, gap <= gap_threshold]
    rounded_dual_image = exact.action(Dyadic.array(approximate_v)).norm_inf()
    true_raw_sum = (du * bq).total() - lamq * du.norm_l1()
    assert true_raw_sum / sigma == lower
    assert eu.norm_inf() / sigma <= 1
    def interval(v):
        return [downward(v), upward(v)]
    exact_info = dict(
        exact_residual_inf=str(rho), raw_dual_numerator_exact=str(true_raw_sum),
        exact_scaled_dual_inf=str(eu.norm_inf()/sigma),
        step_squared_exact=str(step_squared), positive_violation_exact=str(violation),
        exact_adjoint_inf=str(eu.norm_inf()), exact_dual_scale=str(sigma),
        objective_exact=str(primal), certified_lower_exact=str(lower),
        normalized_abs_difference_exact=str(gap), rounded_naive_dual_inf_exact=str(rounded_dual_image),
        step=math.sqrt(float(step_squared)), positive_violation_interval=interval(violation),
        normalized_abs_difference_interval=interval(gap), certified_lower_interval=interval(lower),
        step_met=bool(met[0]), feasibility_met=bool(met[1]), objective_met=bool(met[2]),
        all_three=bool(all(met)), rounded_naive_dual_feasible=bool(rounded_dual_image <= 1),
        rounded_naive_dual_excess_interval=interval(max(Fraction(0), rounded_dual_image-1)),
        original_mixed_diagnostic=dict(original_diag), max_forward_action_error_interval=interval((Dyadic.array(product)-ex).norm_inf()),
        approximate_dual_scale=mixed_scale)
    return exact_info


def check_small_case():
    # Direct rational reference for unequal ranks, asymmetric ridge levels, symmetric input.
    f = np.array([[.1,-.3],[.8,.4],[-.2,.42]])
    g = np.array([[-.6],[.7],[.3]])
    x = np.array([[.1,.2,-.7],[.2,.05,.89],[-.7,.89,-.375]])
    a,c = .15,.075
    ref = lambda v: np.array([Fraction(float(w)) for w in v.flat],dtype=object).reshape(v.shape)
    fq,gq,xq=ref(f),ref(g),ref(x)
    eye=np.eye(x.shape[0],dtype=int).astype(object)
    A=Fraction(a)*eye + fq@fq.T
    C=Fraction(c)*eye + gq@gq.T
    intended=((A@xq)@C + (C@xq)@A) / 2
    out=ExactFactor(f,g,a,c).action(Dyadic.array(x))
    assert all(Fraction(n,out.d) == q for n,q in zip(out.n.flat,intended.flat))


def file_hash(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def provisional(diag):
    return bool(diag['step'] < 5e-4 and diag['positive_constraint_violation'] < 5e-4
                and diag['normalized_primal_dual_difference'] <= 1e-3)


def store_state(payload, step, state, previous, product, negative_scaled_u, approx_scale):
    for name, x, old in zip(('D','Z','U'),state,previous):
        payload[f'{name}_{step}'] = x.copy()
        payload[f'previous_{name}_{step}'] = old.copy()
    payload[f'mixed_forward_{step}'] = product.copy()
    payload[f'naive_scaled_dual_{step}'] = negative_scaled_u.copy()
    payload[f'approximate_scale_{step}'] = np.array(approx_scale)


def reconstruct():
    item = benchmark_instance(100)
    f, g = item['F1'], item['F2']
    alpha, gamma = item['factor'].alpha, item['factor'].gamma
    b, lam, mu, eta = (item[k] for k in ('b','lam','mu','eta'))
    mixed = Float32FactorOperator(f, g, alpha, gamma)
    partition = columns(100,4)
    state = tuple(v.copy() for v in item['initial'])
    payload = dict(F=f, G=g, alpha=np.array(alpha), gamma=np.array(gamma), b=b,
                   lam=np.array(lam), mu=np.array(mu), eta=np.array(eta))
    schedule = []
    residual = mixed.action(state[0], symmetric=True, groups=partition) - state[1] - b
    for step in range(1,CAP+1):
        previous = state
        state,residual,product = ppa_step(mixed,state,residual,b,lam,mu,eta,groups=partition)
        if step not in CHECKPOINTS and step % STRIDE:
            continue
        diag = diagnostics(mixed,state,previous,product,b,lam,groups=partition)
        candidate = provisional(diag)
        schedule.append(dict(iteration=step,**diag,all_three_provisional=candidate))
        if step in CHECKPOINTS or candidate or step == CAP:
            mixed_adjoint = mixed.adjoint(-state[2],symmetric=True,groups=partition)
            scale = max(1.0,float(np.max(np.abs(mixed_adjoint))))
            store_state(payload,step,state,previous,product,-state[2]/scale,scale)
        if candidate and step >= 300:
            break
    return payload, schedule


def numeric_schedule(path):
    with path.open(encoding='utf-8',newline='') as handle:
        rows = list(csv.DictReader(handle))
    return [dict(iteration=int(row['iteration']),
                 all_three_provisional=row['all_three_provisional']=='True',
                 **{k:float(v) for k,v in row.items() if k not in ('iteration','all_three_provisional')})
            for row in rows]


def certify(payload, schedule):
    check_small_case()
    f,g = (payload[k] for k in ('F','G'))
    alpha,gamma,lam,mu,eta = (float(payload[k]) for k in ('alpha','gamma','lam','mu','eta'))
    b = payload['b']
    assert f.shape == g.shape == (100,59) and b.shape==(100,100) and alpha==gamma==.1
    indices=[row['iteration'] for row in schedule]
    assert indices == sorted(set(CHECKPOINTS).union(range(STRIDE,indices[-1]+1,STRIDE)))
    assert all(row['all_three_provisional']==provisional(row) for row in schedule)
    passes=[row['iteration'] for row in schedule if row['all_three_provisional']]
    assert passes in ([],[indices[-1]]) and (passes or indices[-1]==CAP)
    assert indices[-1] <= CAP
    picked=sorted(set(CHECKPOINTS).union([indices[-1]]))
    assert {int(key.removeprefix('previous_D_')) for key in payload if key.startswith('previous_D_')}==set(picked)
    exact=ExactFactor(f,g,alpha,gamma)
    bound=exact.safe_margin(mu, eta)
    assert bound['strictly_positive']
    by_step={row['iteration']:row for row in schedule}
    rows=[]
    for step in picked:
        state=tuple(payload[f'{q}_{step}'] for q in ('D','Z','U'))
        previous=tuple(payload[f'previous_{q}_{step}'] for q in ('D','Z','U'))
        product=payload[f'mixed_forward_{step}']
        approx_scale=float(payload[f'approximate_scale_{step}'])
        naive=payload[f'naive_scaled_dual_{step}']
        assert np.array_equal(naive,-state[2]/approx_scale)
        diag={k:v for k,v in by_step[step].items() if k not in ('all_three_provisional','iteration')}
        # Audit the reported floating quantities using archived actions/dual,
        # and the actual original scalar formulas. Exact-target tests below
        # are independent of these provisional floating-point quantities.
        observed = dict(step=float(np.sqrt(sum(np.sum((v-w)**2) for v,w in zip(state,previous)))),
                        positive_constraint_violation=max(0.0,float(np.abs(product-b).max())-lam),
                        objective=float(np.sum(np.abs(state[0]))),
                        dual_lower_bound=float(-np.sum(naive*b)-lam*np.sum(np.abs(naive))))
        P, ell = observed['objective'], observed['dual_lower_bound']
        observed['normalized_primal_dual_difference'] = abs(P-ell)/max(1.,P,abs(ell))
        assert all(np.isclose(v,diag[name],atol=2e-13,rtol=2e-14) for name,v in observed.items())
        row=exact_checks(exact,b,lam,state,previous,product,approx_scale,naive,diag)
        row.update(step_number=step,all_three_provisional=provisional(diag))
        rows.append(row)
    return dict(revision=39,passed=True,
        scope='Synthetic p=100 rank59 mixed trajectory. The exact target is the real operator defined by the stored binary64 F,G,alpha,gamma and the independently stored binary64 B,lambda. These coefficients distinguish this target from a separately rounded pair of dense covariances. The original input generator materialises the rounded covariances to reproduce stored B. The endpoint certificate consumes the factors, target and stored points, without a dense covariance or reference PPA step.',
        source_baseline='sample_factor38.benchmark_instance(100), original seed rule, initial states, target, lambda and (mu,eta); same binary32 factor actions and K=4 PPA states as the Revision38 mixed-precision audit.',
        design='Four original checkpoints at 1,10,100,300. Exploratory continuation checked on the fixed 100-step schedule to the first provisional joint pass or a 20,000-step cap. Checkpoint and schedule outcomes are kept separate from the principal classification experiments.',
        certificate='The exact rational dual is -U/sigma with sigma=max(1,maxabs(L(U))). The lower bound is calculated from the unrounded rational quotient. Feasibility is for that exact rational dual. The separately archived naive binary64 dual used in the mixed diagnostic is checked directly with the exact factor contractions. The normalized absolute objective difference is a stopping diagnostic. A positive primal violation leaves the point outside the exact box.',
        p=100,rank=59,ridge=0.1,mu=mu,eta=eta,exact_step_condition=bound,
        exact_checks_have_no_timing_claim=True, original_checkpoints=list(CHECKPOINTS),
        extended_diagnostic_frequency=STRIDE,extended_iteration_cap=CAP,
        first_checked_provisional_pass=(passes[0] if passes else None),
        comparison_rule='step < 0.0005, positive violation < 0.0005 and normalized absolute primal-dual difference <= 0.001',
        comparison_target='Stored binary64 states; positive violation, objective, lower bound and normalized objective use exact rational arithmetic, step is compared through its exact squared Frobenius value.',
        small_exact_reference_passed=True,rows=rows)


def verify(directory):
    summary_path=directory/'summary.json'
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    snapshots=directory/'snapshots.npz'
    schedule_path=directory/'schedule.csv'
    assert file_hash(snapshots)==summary['snapshots_sha256']
    assert file_hash(schedule_path)==summary['schedule_sha256']
    for name,expected in summary['source_sha256'].items():
        assert file_hash(ROOT/'code'/name)==expected
    with np.load(snapshots,allow_pickle=False) as arch:
        core=certify(arch,numeric_schedule(schedule_path))
    assert all(summary[k]==v for k,v in core.items())
    return summary


def generate(directory):
    directory.mkdir(parents=True,exist_ok=True)
    payload,schedule=reconstruct()
    summary=certify(payload,schedule)
    snapshots=directory/'snapshots.npz'
    schedule_path=directory/'schedule.csv'
    np.savez_compressed(snapshots,**payload)
    with schedule_path.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(schedule[0]))
        writer.writeheader()
        writer.writerows(schedule)
    summary['snapshots_sha256']=file_hash(snapshots)
    summary['schedule_sha256']=file_hash(schedule_path)
    summary['source_sha256']={name:file_hash(ROOT/'code'/name) for name in
        ('audit_factor_accuracy39.py','benchmark_sample_factor38.py','sample_factor38.py','audit_feasibility35.py')}
    (directory/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generate',action='store_true',help='Explicitly reconstruct the synthetic trajectory evidence.')
    parser.add_argument('--directory',type=Path,default=DEFAULT_OUTPUT,help='Evidence directory for checking or reconstruction.')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.generate:
            generate(args.directory)
        checked=verify(args.directory)
    print('Exact factor-target endpoint checks passed for iterations', [r['step_number'] for r in checked['rows']])
