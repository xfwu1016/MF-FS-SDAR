"""Appendices D and F. Use existing reference pairs without fitting or tuning."""
from pathlib import Path
from fractions import Fraction as Q
import argparse, csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def diagonal_check():
    # Ordered diagonal maps have scalar entries (a_i*c_j+c_i*a_j)/2.
    a, c = (1, 0), (3, 1)
    lam = Q(3, 2)
    g = [Q(a[i]*c[j]+c[i]*a[j], 2) for i in range(2) for j in range(2)]
    b = [(a[i]-c[i])*(i == j) for i in range(2) for j in range(2)]
    assert g == [3, Q(1, 2), Q(1, 2), 0] and b[3] == -1
    x, w = (b[0]+lam)/g[0], -1/g[0]
    assert x == Q(-1, 6) and w == Q(-1, 3)
    assert g[0]*x-b[0] == lam and max(map(abs, b[1:])) < lam
    assert -w > 0 and g[0]*w == -1
    # The off-support coordinates of the multiplier and its image are zero.
    return dict(G_diagonal=' '.join(map(str, g)), b=' '.join(map(str, b)),
                lambda_D=str(lam), X11=str(x), W11=str(w), inactive_residual_max='1',
                inactive_dual_max='0', signed_multiplier=str(-w))


def collect(A, C, B, truth, DS, DT, n, c, pair, file):
    p = len(A)
    assert all(x.shape == (p, p) for x in [C, B, truth, DS, DT])
    np.testing.assert_allclose(A-C, B, rtol=1e-12, atol=1e-12)
    lam = c*np.sqrt(np.log(p)/n)
    s = np.count_nonzero(truth)
    a = np.linalg.eigvalsh(A)[0]*np.linalg.eigvalsh(C)[0]
    assert min(np.linalg.eigvalsh(A)[0], np.linalg.eigvalsh(C)[0]) > 0
    diag = np.outer(np.diag(A), np.diag(C))
    nu = np.max((diag+diag.T)/2)
    k = 2*np.sqrt(s)/a
    tau = 1+k*nu

    def excess(X):
        return max(0., np.abs((A@X@C+C@X@A)/2-B).max()-lam)

    delta = excess(truth)
    ref = np.abs(truth).sum()
    row = dict(p=p, n=n, c=c, pair=pair, source=file, lambda_D=lam, s=s, a=a,
               nu=nu, tau=tau, delta0=delta, l1_truth=ref)
    for name, X in [('DS', DS), ('DT', DT)]:
        mass = np.abs(X).sum()
        xi, eps = max(0., mass-ref), excess(X)
        err = np.linalg.norm(X-truth, 'fro')
        bound = k*(2*lam+delta+eps)+tau*xi
        assert np.isfinite(bound) and bound >= err
        row.update({name+'_'+key: value for key, value in dict(
            l1=mass, xi=xi, epsilon=eps, bound=bound, relerr=err/np.linalg.norm(truth, 'fro')).items()})
    row['bound_reduction_pct'] = 100*(1-row['DS_bound']/row['DT_bound'])
    return row


def pairs():
    for i in range(20):
        file = 'quantization56/simulation_%02d.npz' % i
        with np.load(RESULTS/file, allow_pickle=False) as d:
            for c in [.5, 1, 2]:
                A, C = d['A'], d['C']
                yield collect(A, C, A-C, d['truth'], d['DS_c%g' % c], d['DT_c%g' % c],
                              40, c, i, file)
    file = 'estimator_budget38/fits.npz'
    with np.load(RESULTS/file, allow_pickle=False) as d:
        for i in range(5):
            args = [d['rep%d_%s' % (i, key)] for key in ['A', 'C', 'b', 'truth', 'LP', 'DT_feasible']]
            yield collect(*args, 100, 2, i, file)


def summarize(rows, tol):
    for p, c in sorted(set((r['p'], r['c']) for r in rows)):
        group = [r for r in rows if (r['p'], r['c']) == (p, c)]
        def col(key):
            return np.array([r[key] for r in group])
        data = dict(p=p, c=c, N=len(group), abs_tol=tol)
        for metric in ['xi', 'relerr']:
            x, y = [col(method+'_'+metric) for method in ['DS', 'DT']]
            diff = x-y
            data.update({metric+'_'+key: value for key, value in dict(
                mean_DS=x.mean(), mean_DT=y.mean(), DS_lower=sum(diff < -tol),
                tie=sum(abs(diff) <= tol), DT_lower=sum(diff > tol)).items()})
        data.update(mean_bound_reduction_pct=col('bound_reduction_pct').mean(),
                    positive_delta0=sum(col('delta0') > 0),
                    both_worse_than_zero=sum(np.minimum(col('DS_relerr'), col('DT_relerr')) > 1))
        yield data


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True, type=Path)
    out = ap.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    rows = sorted(pairs(), key=lambda r: (r['p'], r['c'], r['pair']))
    assert len(rows) == 65
    write(out/'pairs.csv', rows)
    write(out/'summary.csv', list(summarize(rows, 1e-6)))
    write(out/'sensitivity.csv', [r for i in range(4, 10) for r in summarize(rows, 10.**(-i))])
    write(out/'diagonal_example.csv', [diagonal_check()])
    print('Checked 65 numerical pairs and the exact diagonal example.')


if __name__ == '__main__':
    main()
