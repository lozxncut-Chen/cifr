import numpy as np
import torch
from scipy.optimize import LinearConstraint, minimize
from scipy.special import logsumexp, ndtr

from base import SHIFT, activation, numerator

PERIOD = 32
GELU_INTERVAL = (-6, 3)
SOFTMAX_INTERVAL = (-9, 6)
FLOOR = 1e-4
SCHEMA = 1


def design(x, order):
    phase = (2 * np.pi / PERIOD) * x[..., None] * np.arange(1, order + 1)
    return np.concatenate((np.ones_like(x[..., None]), np.cos(phase), np.sin(phase)), axis=-1)


def contains(x, interval):
    return (x >= interval[0]) & (x <= interval[1])


def probabilities(x, valid):
    scores = np.where(valid, x, -np.inf)
    return np.exp(scores - logsumexp(scores, axis=-1, keepdims=True))


def regress(x, method, order, tail_weight, interval=GELU_INTERVAL):
    inside = contains(x, interval)
    if not inside.any():
        raise ValueError("No observed GELU activations in the calibration interval")
    weights = np.full(x.shape, 1 / x.size)
    if not inside.all():
        weights[inside] = (1 - tail_weight) / inside.sum()
        weights[~inside] = tail_weight / (~inside).sum()
    features = design(x, order)
    target = x * ndtr(x) - activation(x, method)
    root_weight = np.sqrt(weights)
    ridge = np.sqrt(1e-5) * np.eye(features.shape[-1])
    ridge[0, 0] = 0.0
    coef, *_ = np.linalg.lstsq(
        np.vstack((features * root_weight[:, None], ridge)),
        np.r_[target * root_weight, np.zeros(features.shape[-1])], rcond=None,
    )
    return {"order": order, "tail_weight": tail_weight, "coefficients": coef.tolist()}


def support(method, count):
    center = -SHIFT if method == "2quad" else -PERIOD / 2
    grid = np.linspace(center - PERIOD / 2, center + PERIOD / 2, count)
    base = np.zeros_like(grid) if method == "custom" else numerator(grid, method)
    base_derivative_bound = PERIOD if method == "2quad" else 0
    return grid, base, base_derivative_bound


def certify(coef, method):
    order = (len(coef) - 1) // 2
    grid, base, derivative_bound = support(method, 8193)
    omega = (2 * np.pi / PERIOD) * np.arange(1, order + 1)
    derivative_bound += float(omega @ np.hypot(coef[1:order + 1], coef[order + 1:]))
    grid_min = float(np.min(base + design(grid, order) @ coef))
    lower = grid_min - derivative_bound * (grid[1] - grid[0]) / 2
    shift = max(0.0, FLOOR - lower)
    coef = coef.copy()
    coef[0] += shift
    return coef, {"bias_shift": shift, "real_numerator_lower_bound": lower + shift}


def optimize(x, valid, method, order, full_rows, interval=SOFTMAX_INTERVAL, *,
             min_keys=1, maxiter=100):
    if not full_rows:
        valid = valid & contains(x, interval)
        keep = valid.sum(axis=1) >= min_keys
        x, valid = x[keep], valid[keep]
    if len(x) == 0:
        raise ValueError("No attention rows intersect the calibration interval")
    if min_keys > 1:
        x = np.where(valid, x, 0.0)
    target = probabilities(x, valid)
    base = np.where(valid, numerator(x, method), 0.0)
    features = design(x, order) * valid[..., None]
    feature_sum = features.sum(axis=1)
    base_sum = base.sum(axis=1)
    feature_flat = np.ascontiguousarray(features.reshape(-1, features.shape[-1]))
    entropy = float((target * np.log(np.maximum(target, 1e-300))).sum(axis=1).mean())
    bound = 64 if method == "2quad" else 8
    if method == "custom":
        bound = max(8.0, float(base.max()))
    penalty = 1e-5 / bound**2

    def objective(coef):
        q = base + (feature_flat @ coef).reshape(x.shape)
        z = base_sum + feature_sum @ coef
        safe_q, safe_z = q.clip(min=FLOOR), z.clip(min=FLOOR)
        log_q = np.log(safe_q) + np.minimum(q - FLOOR, 0) / FLOOR
        log_z = np.log(safe_z) + np.minimum(z - FLOOR, 0) / FLOOR
        loss = float(np.mean(log_z - (target * log_q).sum(axis=1)) + entropy + penalty * (coef @ coef))
        grad = ((1 / safe_z) @ feature_sum - (target / safe_q).ravel() @ feature_flat) / len(x)
        return loss, grad + 2 * penalty * coef

    grid, grid_base, _ = support(method, 513)
    constraint = LinearConstraint(design(grid, order), FLOOR - grid_base, np.inf)
    init = np.r_[0.25, np.zeros(2 * order)]
    result = minimize(
        objective, init, method="SLSQP", jac=True, constraints=[constraint],
        bounds=[(-bound, bound)] * len(init), options={"maxiter": maxiter, "ftol": 1e-7},
    )
    coef, certificate = certify(result.x, method)
    return {
        "order": order, "full_rows": full_rows, "coefficients": coef.tolist(),
        "fit_attention_rows": len(x),
        "optimizer_success": bool(result.success), "optimizer_message": result.message,
        "optimizer_iterations": int(result.nit), "fit_kl_before_bias_and_with_penalty": float(result.fun),
        **certificate,
    }


def residual(x, fit):
    coef, order = fit["coefficients"], fit["order"]
    value = coef[0] if isinstance(coef, torch.Tensor) else torch.full_like(x, coef[0])
    phase = (2 * torch.pi / PERIOD) * x
    for k in range(1, order + 1):
        value = value + coef[k] * (phase * k).cos() + coef[order + k] * (phase * k).sin()
    return value
