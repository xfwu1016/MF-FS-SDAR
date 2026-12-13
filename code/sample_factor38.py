"""Low-rank covariance-factor backend for the unchanged common-step SDAR PPA.

Factors have shape p by r. The represented real covariance operators are
A = F1 F1.T and C = F2 F2.T. Materialising these products in binary64 rounds
their entries; therefore this backend does not silently factor or replace
any of the frozen classification covariance arrays.
"""
from __future__ import annotations

import numpy as np


def columns(p, count):
    if not 1 <= count <= p:
        raise ValueError("The number of column groups must lie between 1 and p")
    return tuple(np.asarray(j, dtype=int) for j in np.array_split(np.arange(p), count))


def soft(value, threshold):
    return np.sign(value) * np.maximum(np.abs(value) - threshold, 0.0)


class FactorOperator:
    def __init__(self, first, second, alpha=0.0, gamma=0.0):
        self.first = np.ascontiguousarray(first, dtype=np.float64)
        self.second = np.ascontiguousarray(second, dtype=np.float64)
        if (self.first.ndim != 2 or self.second.ndim != 2
                or self.first.shape[0] != self.second.shape[0]
                or not np.isfinite(self.first).all() or not np.isfinite(self.second).all()):
            raise ValueError("Finite factors with equal row dimension are required")
        self.p = self.first.shape[0]
        self.alpha, self.gamma = float(alpha), float(gamma)
        if self.alpha < 0 or self.gamma < 0:
            raise ValueError("Nonnegative ridge components are required")

    def norm_bound(self):
        return float((self.alpha + np.linalg.norm(self.first, 2)**2)
                     * (self.gamma + np.linalg.norm(self.second, 2)**2))

    def action(self, value, *, symmetric=False, groups=None):
        """Lift summed small contractions; the symmetry shortcut is global."""
        f, g = self.first, self.second
        if symmetric:
            # All contractions are formed from the assembled symmetric state.
            # With positive ridges these products are also needed by the ridge
            # terms; grouping them before lifting avoids repeated p by p work.
            if groups is None or len(groups) == 1:
                dg = value @ g
                df = value @ f if self.gamma else None
            else:
                dg = np.zeros((self.p, g.shape[1]), dtype=f.dtype)
                df = np.zeros((self.p, f.shape[1]), dtype=f.dtype) if self.gamma else None
                for j in groups:
                    block = value[:, j]
                    dg += block @ g[j, :]
                    if self.gamma:
                        df += block @ f[j, :]
            h12 = f.T @ dg
            left = ((f @ h12) + self.alpha*dg) @ g.T
            if self.gamma:
                left += self.gamma*(df @ f.T)
            return self.alpha*self.gamma*value + 0.5*(left+left.T)
        if groups is None or len(groups) == 1:
            h12 = (f.T @ value) @ g
            h21 = h12.T if symmetric else (g.T @ value) @ f
        else:
            h12 = np.zeros((f.shape[1], g.shape[1]), dtype=f.dtype)
            h21 = None if symmetric else np.zeros((g.shape[1], f.shape[1]), dtype=f.dtype)
            for j in groups:
                block = value[:, j]
                h12 += (f.T @ block) @ g[j, :]
                if not symmetric:
                    h21 += (g.T @ block) @ f[j, :]
            if symmetric:
                h21 = h12.T
        first = (f @ h12) @ g.T
        if symmetric:
            result = 0.5 * (first + first.T)
        else:
            result = 0.5 * (first + (g @ h21) @ f.T)
        if self.alpha:
            term = (value @ g) @ g.T
            result += 0.5*self.alpha*(term + (term.T if symmetric else g @ (g.T @ value)))
        if self.gamma:
            term = (value @ f) @ f.T
            result += 0.5*self.gamma*(term + (term.T if symmetric else f @ (f.T @ value)))
        if self.alpha and self.gamma:
            result += self.alpha*self.gamma*value
        return result

    def forward_block(self, value, j):
        """Full residual contribution of one possibly nonsymmetric block."""
        f, g = self.first, self.second
        left_a = self.alpha*value + f @ (f.T @ value)
        left_c = self.gamma*value + g @ (g.T @ value)
        result = 0.5*((left_a @ g[j, :]) @ g.T + (left_c @ f[j, :]) @ f.T)
        result[:, j] += 0.5*(self.gamma*left_a + self.alpha*left_c)
        return result

    def adjoint_preparation(self, multiplier, *, symmetric=False):
        if symmetric:
            # Full matrix states are already part of the PPA. Cache one lift
            # and take its columns, rather than repeating it for every group.
            return dict(full_symmetric_action=self.action(multiplier, symmetric=True))
        f, g = self.first, self.second
        h12 = (f.T @ multiplier) @ g
        h21 = h12.T if symmetric else (g.T @ multiplier) @ f
        ug = multiplier @ g if self.alpha else None
        uf = multiplier @ f if self.gamma else None
        return dict(low_first=f @ h12, low_second=g @ h21, multiplier=multiplier,
                    ug=ug, uf=uf,
                    gtu=ug.T if symmetric and self.alpha else (g.T @ multiplier if self.alpha else None),
                    ftu=uf.T if symmetric and self.gamma else (f.T @ multiplier if self.gamma else None))

    def adjoint_block(self, prepared, j):
        if 'full_symmetric_action' in prepared:
            return prepared['full_symmetric_action'][:, j]
        f, g = self.first, self.second
        result = 0.5*(prepared['low_first'] @ g[j, :].T + prepared['low_second'] @ f[j, :].T)
        if self.alpha:
            result += 0.5*self.alpha*(prepared['ug'] @ g[j, :].T + g @ prepared['gtu'][:, j])
        if self.gamma:
            result += 0.5*self.gamma*(prepared['uf'] @ f[j, :].T + f @ prepared['ftu'][:, j])
        if self.alpha and self.gamma:
            result += self.alpha*self.gamma*prepared['multiplier'][:, j]
        return result

    def adjoint(self, multiplier, *, symmetric=False, groups=None):
        if groups is None or len(groups) == 1:
            return self.action(multiplier, symmetric=symmetric)
        prepared = self.adjoint_preparation(multiplier, symmetric=symmetric)
        result = np.empty((self.p, self.p), dtype=self.first.dtype)
        for j in groups:
            result[:, j] = self.adjoint_block(prepared, j)
        return result


class DenseOperator:
    def __init__(self, first_covariance, second_covariance):
        self.first = np.ascontiguousarray(first_covariance, dtype=np.float64)
        self.second = np.ascontiguousarray(second_covariance, dtype=np.float64)
        self.p = self.first.shape[0]

    def norm_bound(self):
        return float(np.linalg.norm(self.first, 2) * np.linalg.norm(self.second, 2))

    def action(self, value, *, symmetric=False, groups=None):
        first = (self.first @ value) @ self.second
        if symmetric:
            return 0.5 * (first + first.T)
        return 0.5 * (first + (self.second @ value) @ self.first)

    def adjoint(self, multiplier, *, symmetric=False, groups=None):
        # Self-adjoint full operator; K partitions only the thresholding map.
        return self.action(multiplier, symmetric=symmetric)


def ppa_step(operator, state, old_residual, b, lam, mu, eta, *, groups=None, symmetric=True):
    x, z, u = state
    adjoint = operator.adjoint(u, symmetric=symmetric, groups=groups)
    xn = np.empty_like(x)
    for j in groups or (np.arange(x.shape[1]),):
        xn[:, j] = soft(x[:, j] + adjoint[:, j] / eta, 1.0 / eta)
    zn = np.clip(z - u / mu, -lam, lam)
    product = operator.action(xn, symmetric=symmetric, groups=groups)
    residual = product - zn - b
    un = u - 0.5 * mu * (2.0 * residual - old_residual)
    return (xn, zn, un), residual, product


def diagnostics(operator, state, previous, product, b, lam, *, groups=None, symmetric=True):
    x, z, u = state
    step = np.sqrt(sum(float(np.sum((a-bb)**2)) for a, bb in zip(state, previous)))
    feasibility = max(0.0, float(np.max(np.abs(product-b))) - lam)
    dual = -u
    scale = max(1.0, float(np.max(np.abs(operator.adjoint(dual, symmetric=symmetric, groups=groups)))))
    dual = dual / scale
    primal = float(np.sum(np.abs(x)))
    lower = -float(np.sum(dual*b)) - lam*float(np.sum(np.abs(dual)))
    objective = abs(primal-lower)/max(1.0, primal, abs(lower))
    return dict(step=float(step), positive_constraint_violation=feasibility,
                normalized_primal_dual_difference=objective, objective=primal,
                dual_lower_bound=lower)


def metric_norm(state, dense, mu, eta):
    x, z, u = state
    value = (eta*float(np.sum(x*x)) + mu*float(np.sum(z*z))
             + (2.0/mu)*float(np.sum(u*u))
             + 2.0*float(np.sum(dense.action(x)*u)) - 2.0*float(np.sum(z*u)))
    if value < -1e-20:
        raise ValueError("The metric must be positive definite under the safe step")
    return float(np.sqrt(max(0.0, value)))


def benchmark_instance(p, rank=59, seed=3801, ridge=0.1):
    """Two noncommuting PSD factors with a common range and known feasibility.

    The covariance spectra scale as p/r, as for a low-sample covariance.
    These synthetic operator workloads do not modify a classification fit.
    """
    rng = np.random.default_rng(seed + p)
    rank = min(rank, p-1)
    basis, _ = np.linalg.qr(rng.normal(size=(p, rank)))
    rotation, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
    first_spectrum = (p/rank)*rng.uniform(0.6, 1.4, rank)
    second_spectrum = (p/rank)*rng.uniform(0.6, 1.4, rank)
    f = basis * np.sqrt(first_spectrum)
    g = (basis @ rotation) * np.sqrt(second_spectrum)
    factor = FactorOperator(f, g, ridge, ridge)
    a, c = ridge*np.eye(p)+f @ f.T, ridge*np.eye(p)+g @ g.T
    dense = DenseOperator(a, c)
    b = a-c
    lam = 0.05
    upper = factor.norm_bound()
    mu, eta = 1.0/upper, 1.01*upper
    initial = []
    for index, scale in enumerate((0.5, 0.02, 0.5)):
        raw = rng.normal(size=(p, p))
        initial.append(scale*(raw+raw.T)/np.sqrt(2*p if index == 1 else 2))
    initial[1] = np.clip(initial[1], -lam, lam)
    witness = ((basis @ rotation)/(ridge+second_spectrum)) @ (basis @ rotation).T - (basis/(ridge+first_spectrum)) @ basis.T
    return dict(factor=factor, dense=dense, F1=f, F2=g, A=a, C=c, b=b,
                lam=lam, upper=upper, mu=mu, eta=eta, initial=tuple(initial), witness=witness)
