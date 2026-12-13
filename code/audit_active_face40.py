"""Check when an existing D-trace fit also solves the constrained matrix problem.

Only A, C, b, lambda and the signs of the original D-trace fit are read from
each stored dataset. All optimality, uniqueness and descent checks use exact
arithmetic on those binary64 inputs. No LP solution, truth, test labels or
PPA state enters the calculation. By default the archived report is checked
read-only. Use --generate to reconstruct the report in a working copy.
"""
from fractions import Fraction
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integers(array):
    pairs = [float(v).as_integer_ratio() for v in array.flat]
    den = max(d for _, d in pairs)
    return np.asarray([n * (den // d) for n, d in pairs], dtype=object).reshape(array.shape), den


def array_hash(array):
    arr = np.ascontiguousarray(array, dtype='<f8')
    h = hashlib.sha256(str(tuple(array.shape)).encode('ascii') + b':' + arr.tobytes())
    return h.hexdigest()


def fraction_free_echelon(matrix, rhs=None):
    """Bareiss elimination, with every exact division and pivot checked."""
    n = len(matrix)
    a = [[int(v) for v in row] for row in matrix]
    if rhs is not None:
        for row, values in zip(a, rhs):
            row.extend(int(v) for v in values)
    previous = 1
    # Positive leading minors for the covariance matrices and the
    # diagonally symmetrizable positive definite support restriction.
    for k in range(n):
        pivot = a[k][k]
        require(pivot > 0, 'A claimed positive leading principal minor failed')
        for i in range(k + 1, n):
            entry = a[i][k]
            for j in range(k + 1, len(a[i])):
                quotient, remainder = divmod(pivot * a[i][j] - entry * a[k][j], previous)
                require(remainder == 0, 'An exact Bareiss division failed')
                a[i][j] = quotient
            a[i][k] = 0
        previous = pivot
    return a


def solve_integer(matrix, rhs):
    """Return integer solution numerators and common positive denominator."""
    n, m = rhs.shape
    a = fraction_free_echelon(matrix, rhs)
    det = a[-1][n - 1]
    solutions = []
    for col in range(m):
        num = [0] * n
        for i in range(n - 1, -1, -1):
            v = a[i][n + col] * det - sum(a[i][j] * num[j] for j in range(i + 1, n))
            num[i], rem = divmod(v, a[i][i])
            require(rem == 0, 'Exact substitution failed')
        num = np.asarray(num, dtype=object)
        require(np.array_equal(matrix @ num, rhs[:, col] * det), 'Exact restricted system failed')
        solutions.append(num)
    return solutions, det


def rational_vector(numerators, denominator):
    return dict(numerators=[str(int(n)) for n in numerators], denominator=str(int(denominator)))


def audit_rep(A, C, target, lam_array, original, singular=False):
    p = len(A)
    require(A.shape == C.shape == target.shape == original.shape == (p, p), 'Array shapes')
    for matrix in (A, C, target):
        require(np.array_equal(matrix, matrix.T), 'Symmetric covariance and target')
    signs_full = np.sign(original).astype(int)
    require(np.array_equal(signs_full, signs_full.T), 'Original D-trace signs are symmetric')
    ai, da = integers(A)
    ci, dc = integers(C)
    bi, db = integers(target)
    # Independently certify positive definiteness via Sylvester's criterion.
    if singular:
        from itertools import combinations
        # All principal minors characterize PSD for these fixed 3x3 inputs.
        for matrix in (ai,ci):
            assert matrix.shape==(3,3)
            for size in (1,2,3):
                for indexes in combinations(range(3),size):
                    assert determinant(matrix[np.ix_(indexes,indexes)])>=0
            assert determinant(matrix)==0
    else:
        fraction_free_echelon(ai)
        fraction_free_echelon(ci)
    lam = Fraction(float(lam_array))
    require(lam > 0, 'Positive matched tolerance')

    row, col = np.triu_indices(p)
    active = signs_full[row, col] != 0
    indexes = np.flatnonzero(active)
    require(indexes.size > 0 and np.any(~active), 'Nonempty active and inactive sets')
    signed = np.asarray(signs_full[row[active], col[active]].tolist(), dtype=object)
    weights = np.asarray(np.where(row[active] == col[active], 1, 2).tolist(), dtype=object)
    # An upper-triangle coordinate represents both symmetric entries.
    # Columns of K map this parameterization to the actual upper triangle
    # of (A D C+C D A)/2, scaled by the common dyadic denominator.
    base = 2 * da * dc
    denom = max(base, db, lam.denominator)
    K = np.empty((len(row), len(indexes)), dtype=object)
    for j, idx in enumerate(indexes):
        u, v = row[idx], col[idx]
        values = ai[row, u] * ci[v, col] + ci[row, u] * ai[v, col]
        if u != v:
            values += ai[row, v] * ci[u, col] + ci[row, v] * ai[u, col]
        K[:, j] = values * (denom // base)
    scaled_b = bi[row, col] * (denom // db)
    lam_num = lam.numerator * (denom // lam.denominator)
    block = K[active, :]
    # Invertibility on the symmetric support does not by itself verify the
    # ordered-entry restriction used by the theorem. Check that full space too.
    sr,sc=np.nonzero(signs_full)
    fullblock=np.asarray([[int(ai[i,u]*ci[v,j]+ci[i,u]*ai[v,j]) for u,v in zip(sr,sc)]
                         for i,j in zip(sr,sc)],dtype=object)
    assert np.array_equal(fullblock,fullblock.T)
    fraction_free_echelon(fullblock)
    require(np.array_equal(weights[:, None] * block, (weights[:, None] * block).T),
            'Weighted Frobenius adjoint identity on the support')
    rhs = np.column_stack((scaled_b[active] - lam_num * signed, denom * signed))
    (xn, wn), det = solve_integer(block, rhs)
    unit = denom * det
    resnum = K @ xn - scaled_b * det
    dualnum = K @ wn
    bound = lam_num * det
    require(min(xn * signed) > 0 and np.array_equal(resnum[active], -bound * signed),
            'Exact D-trace support signs and KKT saturation')
    res_margin = Fraction(int(bound - max(abs(resnum[~active]))), unit)
    require(res_margin > 0, 'Exact D-trace inactive residuals must lie strictly within the box')
    require(np.array_equal(dualnum[active], unit * signed), 'Required active dual subgradient')
    dual_margin = Fraction(int(unit - max(abs(dualnum[~active]))), unit)
    sign_margin = Fraction(int(min(wn * signed)), det)
    mass = Fraction(int(weights @ abs(xn)), det)
    share = sign_margin > 0 and dual_margin > 0
    result = dict(
        input_arrays_sha256={name: array_hash(value) for name, value in
            [('A', A), ('C', C), ('b', target), ('lambda', lam_array), ('DT_original', original)]},
        tolerance_exact=str(lam), active_upper_coordinates=len(indexes),
        exact_positive_definite_covariances=not singular, exact_positive_semidefinite_covariances=True,
        exact_restricted_positive_definite=True, exact_unique_dtrace_optimizer=True,
        minimum_signed_coefficient_exact=str(Fraction(int(min(xn*signed)), det)),
        inactive_residual_margin_exact=str(res_margin),
        minimum_signed_multiplier_exact=str(sign_margin), inactive_subgradient_margin_exact=str(dual_margin),
        exact_dtrace_mass=str(mass), active_coordinates_one_based=[
            [int(row[idx])+1, int(col[idx])+1, int(s)] for idx, s in zip(indexes, signed)],
        active_primal=rational_vector(xn,det), active_multiplier=rational_vector(wn,det),
    )
    if share:
        dual_value = Fraction(int(weights @ (wn * scaled_b[active]) - lam_num * (weights @ abs(wn))), unit)
        require(dual_value == mass, 'Exact primal and dual objectives must agree')
        result.update(conclusion='same unique optimizer', exact_ds_dual_value=str(dual_value),
                      exact_primal_dual_gap='0')
    elif sign_margin >= 0 and dual_margin >= 0:
        dual_value = Fraction(int(weights @ (wn * scaled_b[active]) - lam_num * (weights @ abs(wn))), unit)
        require(dual_value == mass, 'Exact primal-dual agreement with a non-strict certificate')
        result.update(conclusion='common optimizer, uniqueness unresolved by strict test',
                      exact_ds_dual_value=str(dual_value), exact_primal_dual_gap='0')
    elif sign_margin < 0:
        # A contrary multiplier gives an explicit feasible descent direction.
        # Only residual j moves on the current active face, inward by sign_j.
        j = int(np.argmin(wn * signed))
        direction_rhs = np.zeros((len(indexes), 1), dtype=object)
        direction_rhs[j, 0] = int(signed[j]) * denom
        (hn,), ddet = solve_integer(block, direction_rhs)
        require(ddet == det, 'Descent system has the same determinant')
        slope = Fraction(int(weights @ (signed * hn)), det)
        require(slope == Fraction(int(weights[j] * signed[j] * wn[j]), det) < 0,
                'Exact negative coefficient-mass directional derivative')
        image = K @ hn
        exact_steps = [2*lam]
        for xx, hh, ss in zip(xn, hn, signed):
            if int(hh * ss) < 0:
                exact_steps.append(Fraction(-int(xx), int(hh)))
        for rr, gg in zip(resnum[~active], image[~active]):
            if gg:
                exact_steps.append(Fraction(int((bound if gg>0 else -bound) - rr), int(gg)))
        step = min(exact_steps)
        require(step > 0, 'Positive feasible descent distance')
        lnum = step.denominator*xn + step.numerator*hn
        moved = step.denominator*resnum + step.numerator*image
        require(max(abs(moved)) <= step.denominator*bound, 'Explicit competing point is exactly feasible')
        decreased_mass = Fraction(int(weights @ abs(lnum)), det*step.denominator)
        require(decreased_mass == mass+step*slope < mass, 'Explicit feasible mass is strictly smaller')
        idx = indexes[j]
        result.update(conclusion='different optimizers, explicit feasible descent',
                      contrary_multiplier_one_based=[int(row[idx])+1,int(col[idx])+1],
                      number_of_contrary_multipliers=int(sum(v<0 for v in wn*signed)),
                      active_descent_direction=rational_vector(hn,det),
                      directional_mass_derivative_exact=str(slope), feasible_step_exact=str(step),
                      feasible_competitor_mass_exact=str(decreased_mass),
                      achieved_relative_mass_decrease_exact=str(1-decreased_mass/mass))
    else:
        # The exact KKT face and strict inactive residuals were verified above.
        # Necessity of the remaining dual inequality proves separation here.
        require(dual_margin < 0, 'The remaining exact rejection violates the inactive dual inequality')
        result.update(conclusion='different optimizers, inactive dual inequality violated')
    return result


def determinant(matrix):
    a=[[Fraction(int(q)) for q in row] for row in matrix]
    value=Fraction(1)
    for i in range(len(a)):
        pivot=next((k for k in range(i,len(a)) if a[k][i]),None)
        if pivot is None:return Fraction(0)
        if pivot!=i:a[i],a[pivot]=a[pivot],a[i];value=-value
        d=a[i][i];value*=d
        for k in range(i+1,len(a)):
            ratio=a[k][i]/d
            for j in range(i+1,len(a)):a[k][j]-=ratio*a[i][j]
    return value

def discover(A,C,b,lam):
    # Fixed FISTA protocol; discovery is not the exact decision.
    L=np.linalg.norm(A,2)*np.linalg.norm(C,2)
    x=np.zeros_like(A);y=x.copy();t=1.;small=0
    for it in range(1,200001):
        v=y-((A@y@C+C@y@A)/2-b)/L
        z=np.sign(v)*np.maximum(abs(v)-lam/L,0)
        change=float(np.max(abs(z-x)))
        small=small+1 if change<1e-11 else 0
        nt=(1+np.sqrt(1+4*t*t))/2
        y=z+(t-1)/nt*(z-x);x=z;t=nt
        if small>=50:break
    signs=np.where(abs(x)>1e-8,np.sign(x),0)
    return signs,it,change

def build(root, proposals=None):
    cohort=[]
    with np.load(root/'results/estimator_budget38/fits.npz',allow_pickle=False) as fits:
        for rep in range(5):
            cert=audit_rep(*(fits['rep'+str(rep)+'_'+key] for key in ('A','C','b','lambda','DT_original')))
            cohort.append(dict(replicate=rep,**cert))
    q=np.array([[1.,0.],[0.,1.],[1.,1.]])
    A=q@np.diag([2.,1.])@q.T;C=q@np.array([[1.,.5],[.5,2.]])@q.T;b=A-C
    singular=[]
    for case_index,ratio in enumerate((.25,.5,.75)):
        lam=float(ratio*np.max(abs(b)))
        if proposals is None:
            signs,it,change=discover(A,C,b,lam)
        else:
            proposal=proposals[case_index]
            assert proposal['ratio']==ratio
            signs=np.asarray(proposal['discovered_signs'],dtype=float)
            it,change=proposal['discovery_iterations'],proposal['discovery_last_change']
        record=dict(ratio=ratio,p=3,covariance_rank=2,lambda_exact=str(Fraction(lam)),
                    discovery_iterations=it,discovery_last_change=change,
                    discovered_signs=signs.astype(int).tolist(),all_cases_reported=True)
        try:
            cert=audit_rep(A,C,b,np.array(lam),signs,singular=True)
            record.update(exact_checks_passed=True,certificate=cert)
        except (ValueError,AssertionError) as e:
            record.update(exact_checks_passed=False,conclusion='inconclusive',reason=str(e))
        singular.append(record)
    return dict(revision=40,passed=True,checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        historical_inputs_sha256=hashlib.sha256((root/'results/estimator_budget38/fits.npz').read_bytes()).hexdigest(),
        historical_certificates=cohort,singular_covariances=dict(Q=q.tolist(),A=A.tolist(),C=C.tolist(),B=b.tolist()),
        singular_cases=singular,protocol='Revision40_Writing_Contract.md: fixed three ratios, fixed support discovery and cap; all cases retained. Exact PSD minors and full ordered-support positive definiteness are checked, not inferred from a symmetric solve.',
        scope='Established KKT logic specialized to the matrix operator. These deterministic applicability checks establish no statistical or computational superiority.')

def main():
    from threadpoolctl import threadpool_limits
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--generate',action='store_true');args=parser.parse_args()
    path=root/'results/active_face40/summary.json'
    archived=None if args.generate else json.loads(path.read_text(encoding='utf-8'))
    with threadpool_limits(limits=1):result=build(root,None if archived is None else archived['singular_cases'])
    if args.generate:
        path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    else:assert json.loads(path.read_text(encoding='utf-8'))==result
    for row in result['singular_cases']:
        print(row['ratio'],row.get('certificate',{}).get('conclusion',row.get('reason')),flush=True)

if __name__=='__main__':main()
