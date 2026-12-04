import itertools

import numpy as np
import torch
import torch.nn.functional as F

from .fourier import (
    FLOOR, GELU_INTERVAL, PERIOD, SCHEMA, SOFTMAX_INTERVAL,
    contains, optimize, regress,
)

SOFTMAX_STRENGTHS = (0.125, 0.25, 0.5, 0.75, 1.0)


def binary(logits):
    return logits.double()[:, 1] - logits.double()[:, 0]


def loss(margin, target):
    delta = (margin - target) / (1 + target.abs())
    return F.smooth_l1_loss(delta, torch.zeros_like(delta))


def gaps(logits, reference):
    if reference.shape[-1] == 2:
        return binary(logits)
    winner = reference.argmax(dim=-1, keepdim=True)
    return (logits.gather(1, winner) - logits).scatter(1, winner, torch.inf).double()


def margins(logits, reference):
    margins = gaps(logits, reference)
    return margins if margins.ndim == 1 else margins.min(dim=-1).values


def objective(logits, reference):
    if reference.shape[-1] == 2:
        return loss(binary(logits), binary(reference))
    rivals = ~F.one_hot(reference.argmax(dim=-1), reference.shape[-1]).bool()
    return loss(
        gaps(logits, reference)[rivals],
        gaps(reference, reference)[rivals],
    )


def compare(logits, reference):
    margin = margins(logits, reference)
    target = margins(reference, reference)
    return {
        "kl": max(0.0, float(F.kl_div(
            logits.double().log_softmax(dim=-1), reference.double().log_softmax(dim=-1),
            log_target=True, reduction="batchmean",
        ))),
        "margin_loss": float(objective(logits, reference)),
        "margin_mae": float((margin - target).abs().mean()),
        "reference_agreement": float((logits.argmax(-1) == reference.argmax(-1)).double().mean()),
    }


def calibrate(engine, fit_rows, selection, gelu, attention, orders, seed,
              samples=None, gelu_interval=GELU_INTERVAL, softmax_interval=SOFTMAX_INTERVAL):
    if samples is None:
        _, *samples = engine.forward(fit_rows, rng=np.random.default_rng(seed))
    x, rows, valid = samples
    if not selection:
        raise ValueError("Coefficient selection requires at least one example")
    teacher, _ = engine.forward(selection)
    valid_scores = rows[valid]
    labels = [row.get("label") for row in selection]
    selection_objective = "margin"
    if any(label is not None for label in labels):
        if any(type(label) is not int or not 0 <= label < teacher.shape[-1] for label in labels):
            raise ValueError("Selection labels must be integer class indices")
        labels = torch.tensor(labels, device=teacher.device)
        selection_objective = "positive_f1" if teacher.shape[-1] == 2 else "accuracy"

    def score(g, a, gelu_method="exact", attention_method="exact"):
        logits, stats = engine.forward(selection, gelu_method, attention_method, g, a)
        if a is not None and (stats["negative_attention_rows"] or stats["nonpositive_denominator_rows"]):
            return None
        errors = compare(logits, teacher)
        result = {"selection_kl": errors["kl"], "selection_margin_loss": errors["margin_loss"],
                  "selection_reference_agreement": errors["reference_agreement"]}
        if selection_objective != "margin":
            predictions = logits.argmax(-1)
            accuracy = float((predictions == labels).double().mean())
            result["selection_accuracy"] = accuracy
            if selection_objective == "positive_f1":
                predicted_positive = predictions == 1
                actual_positive = labels == 1
                denominator = (predicted_positive.sum() + actual_positive.sum()).clamp_min(1)
                result["selection_f1"] = float(2 * (predicted_positive & actual_positive).sum() / denominator)
        return result

    def rank(candidate):
        return (-candidate.get("selection_f1", 0.0), -candidate.get("selection_accuracy", 0.0),
                candidate["selection_margin_loss"], candidate["selection_kl"])

    def activations(values, fit_orders, origin):
        return [
            dict(regress(values, gelu, order, tail, gelu_interval), calibration_inputs=origin)
            for order, tail in itertools.product(fit_orders, (0.02, 0.15, 0.5))
        ] if gelu != "exact" else []

    def numerators(values, mask, fit_orders, origin):
        fits = []
        if attention != "exact":
            for order in fit_orders:
                fit = optimize(values, mask, attention, order, False, softmax_interval,
                               min_keys=2, maxiter=500)
                print(f"{attention} K={order} inputs={origin}: {fit['optimizer_message']}", flush=True)
                for strength in SOFTMAX_STRENGTHS:
                    fits.append(dict(
                        fit, calibration_inputs=origin, strength=strength,
                        coefficients=[strength * value for value in fit["coefficients"]],
                        bias_shift=strength * fit["bias_shift"],
                        real_numerator_lower_bound=strength * fit["real_numerator_lower_bound"],
                    ))
        return fits

    if attention != "exact" and valid_scores.size == 0:
        raise ValueError("No valid attention logits sampled for Softmax calibration")
    gs = activations(x, orders, "reference")
    for g in gs:
        g.update(score(g, None, gelu))
    ats = []
    for a in numerators(rows, valid, orders, "reference"):
        result = score(None, a, attention_method=attention)
        if result is not None:
            a.update(result)
            ats.append(a)
    if attention != "exact" and not ats:
        raise RuntimeError("No corrected attention candidate passed the selection-set support check")
    gs.sort(key=rank)
    ats.sort(key=rank)

    def pair(g, a):
        result = score(g, a, gelu, attention)
        if result is not None:
            return dict(result, gelu=g, softmax=a)

    pairs, comparisons = [], {}
    single_g = gs[0] if gs else None
    single_a = ats[0] if ats else None
    best = {"gelu": single_g, "softmax": single_a}
    if bool(gs) != bool(ats):
        selected = single_g if gs else single_a
        best.update({key: value for key, value in selected.items() if key.startswith("selection_")})
    if gs and ats:
        pairs = [result for result in itertools.starmap(pair, itertools.product(gs, ats))
                 if result is not None]
        if not pairs:
            raise RuntimeError("No joint candidate passed the selection-set support check")
        best = min(pairs, key=rank)
        _, rollout_x, rollout_rows, rollout_valid = engine.forward(
            fit_rows, gelu, attention, best["gelu"], best["softmax"], rng=np.random.default_rng(seed),
        )
        new_gs = activations(rollout_x, [best["gelu"]["order"]], "joint_rollout")
        new_ats = numerators(rollout_rows, rollout_valid, [best["softmax"]["order"]], "joint_rollout")
        for g, a in itertools.product([best["gelu"], *new_gs], [best["softmax"], *new_ats]):
            if g is not best["gelu"] or a is not best["softmax"]:
                result = pair(g, a)
                if result is not None:
                    pairs.append(result)
        best = min(pairs, key=rank)
        comparisons["coarse_both"] = pair(None, None)

    return {
        "schema": SCHEMA, "period": PERIOD, "coefficient_layout": "bias, cos(1..K), sin(1..K)",
        "gelu_method": gelu, "softmax_method": attention,
        "gelu_interval": gelu_interval, "softmax_interval": softmax_interval,
        "gelu_interval_coverage": float(contains(x, gelu_interval).mean()) if x.size else None,
        "softmax_interval_coverage": float(contains(valid_scores, softmax_interval).mean()) if valid_scores.size else None,
        "softmax_floor": FLOOR, "fit_examples": len(fit_rows), "selection_examples": len(selection),
        "sampled_gelu_values": len(x), "sampled_attention_rows": len(rows), "seed": seed,
        "orders": orders, "gelu_candidates": gs, "softmax_candidates": ats, "pair_candidates": pairs,
        "selection_objective": selection_objective,
        "selection_controls": comparisons,
        "selected_pair": best,
        "selected_gelu_only": single_g, "selected_softmax_only": single_a,
    }
