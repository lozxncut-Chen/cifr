import json

import numpy as np
from scipy.special import ndtr

from base import activation, numerator
from calibration.fourier import GELU_INTERVAL, contains, design, probabilities
from calibration.select import margins, compare


def metrics(logits, labels):
    pred = logits.argmax(dim=-1).numpy()
    classes = logits.shape[-1]
    confusion = np.bincount(classes * labels + pred, minlength=classes**2).reshape(classes, classes)
    if classes > 2:
        true = confusion.sum(axis=1)
        predicted = confusion.sum(axis=0)
        correct = int(confusion.trace())
        total = len(labels)
        denom = float(total**2 - np.dot(true, true)) * float(total**2 - np.dot(predicted, predicted))
        counts = true + predicted
        f1 = np.divide(2 * confusion.diagonal(), counts, out=np.zeros(classes), where=counts != 0)
        return {
            "accuracy": correct / total, "f1": float(f1.mean()), "f1_average": "macro",
            "mcc": float((correct * total - np.dot(true, predicted)) / np.sqrt(denom)) if denom else 0.0,
            "correct": correct, "total": total, "prediction_counts": predicted.tolist(),
            "label_counts": true.tolist(), "confusion": confusion.tolist(), "predictions": pred.tolist(),
        }
    tn, fp, fn, tp = confusion.ravel().tolist()
    f1_den = 2 * tp + fp + fn
    mcc_den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))**0.5
    return {
        "accuracy": (tp + tn) / len(labels), "f1": 2 * tp / f1_den if f1_den else 0.0,
        "mcc": (tp * tn - fp * fn) / mcc_den if mcc_den else 0.0,
        "correct": tp + tn, "total": len(labels), "prediction_counts": [tn + fn, tp + fp],
        "label_counts": [tn + fp, tp + fn], "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "predictions": pred.tolist(),
    }


def diagnose(engine, examples, fit):
    _, x, rows, valid = engine.forward(examples, rng=np.random.default_rng(fit["seed"] + 1))
    result = {}
    gm, am = fit["gelu_method"], fit["softmax_method"]
    g, a = fit["selected_pair"]["gelu"], fit["selected_pair"]["softmax"]
    if g is not None:
        inside = contains(x, fit.get("gelu_interval", GELU_INTERVAL))
        target = x * ndtr(x)
        base = activation(x, gm)
        corrected = base + design(x, g["order"]) @ g["coefficients"]
        result["gelu"] = {
            name: {
                "samples": int(mask.sum()),
                **{method: float(np.abs(value[mask] - target[mask]).mean()) if mask.any() else None
                   for method, value in (("coarse_mae", base), ("cifr_mae", corrected))},
            }
            for name, mask in (("all", np.ones(x.shape, dtype=bool)), ("inside", inside), ("outside", ~inside))
        }
    if a is not None:
        p = probabilities(rows, valid)
        base = numerator(rows, am)
        corrected = base + design(rows, a["order"]) @ a["coefficients"]
        result["softmax"] = {}
        for name, q in (("coarse", base), ("cifr", corrected)):
            support = np.all(~valid | (q > 0), axis=1)
            safe = np.where(valid, q.clip(min=1e-8), 0.0)
            normalized = safe / safe.sum(axis=1, keepdims=True)
            kl = (p * (np.log(p.clip(min=1e-300)) - np.log(normalized.clip(min=1e-300)))).sum(axis=1)
            result["softmax"][name] = {
                "sampled_rows": len(rows), "strict_positive_rows": int(support.sum()),
                "kl_with_numerator_floor_1e-8": float(kl.mean()),
            }
    return result


def evaluate(engine, examples, fit):
    if any(not isinstance(row.get("label"), int) for row in examples):
        raise ValueError("Evaluation requires integer class labels")
    labels = np.asarray([row["label"] for row in examples], dtype=np.int64)
    g, a = fit["gelu_method"], fit["softmax_method"]
    pair = fit["selected_pair"]
    configs = {"plaintext": ("exact", "exact", None, None)}
    if g != "exact":
        configs["coarse_gelu_only"] = (g, "exact", None, None)
        configs["cifr_gelu_only"] = (g, "exact", fit["selected_gelu_only"], None)
    if a != "exact":
        configs["coarse_softmax_only"] = ("exact", a, None, None)
        configs["cifr_softmax_only"] = ("exact", a, None, fit["selected_softmax_only"])
    if g != "exact" and a != "exact":
        configs["coarse_both"] = (g, a, None, None)
        configs["cifr_both"] = (g, a, pair["gelu"], pair["softmax"])
        configs["dual_gelu_residual_only"] = (g, a, pair["gelu"], None)
        configs["dual_softmax_residual_only"] = (g, a, None, pair["softmax"])
        for name, control in fit.get("selection_controls", {}).items():
            if name != "coarse_both":
                configs[name] = (g, a, control["gelu"], control["softmax"])
    results = {}
    evaluated = {}
    for name, config in configs.items():
        key = json.dumps(config, sort_keys=True)
        if key not in evaluated:
            evaluated[key] = engine.forward(examples, *config)
        logits, stats = evaluated[key]
        if name == "plaintext":
            reference = logits
            if np.any((labels < 0) | (labels >= reference.shape[-1])):
                raise ValueError("Evaluation labels must index the checkpoint logits")
        results[name] = {
            **metrics(logits, labels), **stats,
            "against_reference": compare(logits, reference),
            "margins": margins(logits, reference).tolist(),
        }
        print(name, {k: v for k, v in results[name].items() if k not in ("predictions", "margins")}, flush=True)
    return {"classifier_arithmetic": "plaintext float32", "end_to_end": results, "operators_on_reference_activations": diagnose(engine, examples, fit)}
