import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.special import ndtr

from base import activation, numerator
from calibration.fourier import GELU_INTERVAL, PERIOD, SOFTMAX_INTERVAL, design, probabilities

ORDERS = (0, 1, 2, 4, 8, 16, 32, 64)
METHODS = ("fourier", "relu", "quad")
WIDE = (-PERIOD / 2, PERIOD / 2)
FLOOR = 2e-6


def coarse(x, operator, method):
    if method == "fourier":
        return np.zeros_like(x)
    if operator == "gelu":
        return activation(x, method)
    return numerator(x, "2" + method)


def gelu(interval):
    lo, hi = interval
    train = np.linspace(lo, hi, 2049)
    test = np.r_[lo, lo + (hi - lo) * (np.arange(8192) + 0.5) / 8192, hi]
    edges = np.array(WIDE)
    target = train * ndtr(train)
    exact = test * ndtr(test)
    results = []
    for n in ORDERS:
        a, b, endpoints = design(train, n), design(test, n), design(edges, n)
        ridge = np.eye(2 * n + 1) * 1e-5
        ridge[0, 0] = 0
        gram = a.T @ a / len(train) + ridge
        for method in METHODS:
            rhs = a.T @ (target - coarse(train, "gelu", method)) / len(train)
            coef = np.linalg.solve(gram, rhs) if n else np.zeros(1)
            errors = b @ coef + coarse(test, "gelu", method) - exact
            collision = endpoints @ coef + coarse(edges, "gelu", method)
            results.append(dict(method=method, n=n, coefficients=coef.tolist(),
                                mae=float(np.abs(errors).mean()), rmse=float(np.sqrt(np.mean(errors**2))),
                                max_error=float(np.abs(errors).max()), period_pair=collision.tolist(),
                                period_pair_max_error=float(np.abs(collision - edges * ndtr(edges)).max())))
    return results


def regress(a, b, baseline, target, constraint):
    weights = 1 / (target + 0.005)
    ridge = np.eye(a.shape[-1]) * 1e-7
    ridge[0, 0] = 0
    hessian = (a.T * weights) @ a / len(a) + ridge
    rhs = a.T @ (weights * (target - baseline)) / len(a)
    coef = np.linalg.solve(hessian, rhs)
    if np.min(b @ coef - constraint.lb) >= 0:
        return coef, 0

    def objective(c):
        hc = hessian @ c
        return 0.5 * (c @ hc) - rhs @ c, hc - rhs

    initial = np.zeros_like(coef)
    initial[0] = 1.0
    result = minimize(objective, initial, jac=True, method="SLSQP", constraints=[constraint],
                      options={"maxiter": 500, "ftol": 1e-12})
    if not result.success or np.min(b @ result.x - constraint.lb) < -1e-8:
        raise RuntimeError(f"Softmax fit failed at N={(len(coef) - 1) // 2}: {result.message}")
    return result.x, int(result.nit)


def refine(coef, constraint, x, mask, method, scale):
    order = (len(coef) - 1) // 2
    a = design(x, order) * mask[..., None]
    flat = np.ascontiguousarray(a.reshape(-1, a.shape[-1]))
    rowfeat = a.sum(axis=1)
    baseline = np.where(mask, coarse(x, "softmax", method) / scale, 0.0)
    target = probabilities(x, mask)

    def objective(c):
        q = baseline + (flat @ c).reshape(x.shape)
        z = q.sum(axis=1)
        safeq, safez = q.clip(min=FLOOR), z.clip(min=FLOOR)
        logq = np.log(safeq) + np.minimum(q - FLOOR, 0) / FLOOR
        logz = np.log(safez) + np.minimum(z - FLOOR, 0) / FLOOR
        value = (logz - (target * logq).sum(axis=1)).mean() + 1e-7 * (c @ c)
        gradient = ((1 / safez) @ rowfeat - (target / safeq).ravel() @ flat) / len(x)
        return value, gradient + 2e-7 * c

    result = minimize(objective, coef, jac=True, method="SLSQP", constraints=[constraint],
                      options={"maxiter": 1500, "ftol": 1e-7})
    if not result.success or np.min(constraint.A @ result.x - constraint.lb) < -1e-8:
        raise RuntimeError(f"Softmax row fit failed: {method}/{order}: {result.message}")
    return result.x, int(result.nit)


def sample(rng, count):
    rows = rng.uniform(*SOFTMAX_INTERVAL, size=(count, 16))
    mask = np.arange(rows.shape[1]) < rng.integers(2, rows.shape[1] + 1, size=(len(rows), 1))
    return rows, mask


def softmax():
    lo, hi = SOFTMAX_INTERVAL
    train = np.linspace(lo, hi, 1025)
    grid = np.sort(np.r_[train, 0.0])
    check = np.sort(np.r_[np.linspace(lo, hi, 8193), 0.0])
    target = np.exp(train - hi)
    rows, mask = sample(np.random.default_rng(2027), 2048)
    prior, visible = sample(np.random.default_rng(2026), 384)
    exact = probabilities(rows, mask)
    pair = np.array([[-PERIOD / 2, -4], [PERIOD / 2, -4]])
    results, refined = [], []
    for n in ORDERS:
        a, b, samples = design(train, n), design(grid, n), design(rows, n)
        dense, endpoints = design(check, n), design(pair, n)
        omega2 = ((2 * np.pi / PERIOD) * np.arange(1, n + 1)) ** 2
        for method in METHODS:
            baseline = coarse(train, "softmax", method)
            scale = max(1.0, float(baseline.max()))
            checkbase = coarse(check, "softmax", method)
            testbase = coarse(rows, "softmax", method)
            pairbase = coarse(pair, "softmax", method)
            if n:
                gridbase = coarse(grid, "softmax", method)
                constraint = LinearConstraint(b, FLOOR - gridbase / scale, np.inf)
                coef, iterations = regress(a, b, baseline / scale, target, constraint)
                fits = [(results, coef, iterations)]
                if n in (1, 4, 16):
                    rowcoef, rowiters = refine(coef, constraint, prior, visible, method, scale)
                    fits.append((refined, rowcoef, rowiters))
            else:
                fits = [(results, np.array([float(method == "fourier")]) / scale, 0)]
            for table, scaled, iterations in fits:
                coef = scaled * scale
                bias_shift = 0.0
                if n:
                    curvature = float(omega2 @ np.hypot(coef[1:n + 1], coef[n + 1:]))
                    curvature += 2 * (method == "quad")
                    sampled_min = (dense @ coef + checkbase).min()
                    lower = sampled_min - curvature * np.diff(check).max()**2 / 8
                    bias_shift = max(0.0, FLOOR * scale - lower)
                    coef[0] += bias_shift
                qmin = float((dense @ coef + checkbase).min())
                q = np.where(mask, samples @ coef + testbase, 0.0)
                total = q.sum(axis=1, keepdims=True)
                if qmin < 0 or np.any(q < 0) or (n and np.any(total <= 0)):
                    raise RuntimeError(f"Invalid in-domain Softmax numerator: {method}/{n}, minimum {qmin}")
                p = np.divide(q, total, out=mask / mask.sum(axis=1, keepdims=True), where=total > 0)
                terms = exact * (np.log(exact.clip(min=1e-300)) - np.log(p.clip(min=1e-300)))
                zero = (mask & (q == 0)) & (total > 0)
                tv = np.abs(p - exact).sum(axis=1) / 2
                collision = endpoints @ coef + pairbase
                table.append(dict(method=method, n=n, coefficients=coef.tolist(),
                                  mean_kl_nats=None if zero.any() else float(terms.sum(axis=1).mean()),
                                  infinite_kl_rows=int(zero.any(axis=1).sum()),
                                  mean_tv=float(tv.mean()), max_tv=float(tv.max()),
                                  zero_sum_rows=int(np.count_nonzero(total == 0)), min_numerator=qmin,
                                  probability_sum_error=float(np.abs(p.sum(axis=1) - 1).max()),
                                  optimizer_iterations=iterations, bias_shift=bias_shift,
                                  period_pair_numerators=collision.tolist()))
    return results, refined


def main():
    parser = argparse.ArgumentParser(description="Compare toy GELU and masked Softmax approximations.")
    parser.add_argument("--output", type=Path, default=Path("toy/results.json"),
                        help="JSON file for fitted coefficients and floating-point errors (default: %(default)s)")
    args = parser.parse_args()
    numerators, rows = softmax()
    result = {
        "period": PERIOD, "orders": ORDERS, "gelu_interval": GELU_INTERVAL,
        "gelu_wide_interval": WIDE, "softmax_interval": SOFTMAX_INTERVAL,
        "gelu": gelu(GELU_INTERVAL), "gelu_wide": gelu(WIDE), "softmax": numerators,
        "softmax_row_kl": rows,
        "softmax_period_pair": [[-PERIOD / 2, -4], [PERIOD / 2, -4]],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
