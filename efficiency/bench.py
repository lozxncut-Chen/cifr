import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

from backend.data import write
from base import activation, numerator, verify
from calibration.fourier import PERIOD, design, probabilities
from efficiency.protocol import FRACTIONAL_BITS, MODULUS, SCALE, prepare, share

VENDOR = Path(__file__).resolve().parents[1] / "vendor"
sys.path.insert(0, str(VENDOR))
import crypten
from crypten import communicator
from crypten.config import cfg
from crypten.mpc import MPCTensor

NR_ITERS = 24


def inputs(samples):
    if samples is None:
        rng = np.random.default_rng(2027)
        gelu = np.r_[np.linspace(-16, 16, 64), rng.normal(-0.5, 3, 960)]
        scores = rng.uniform(-9, 6, size=(32, 16))
        mask = np.arange(16)[None, :] < np.arange(32)[:, None] % 16 + 1
        return gelu, scores, mask
    gelu, scores, valid = samples
    gelu_indices = np.linspace(0, len(gelu) - 1, min(1024, len(gelu)), dtype=int)
    row_indices = np.linspace(0, len(scores) - 1, min(32, len(scores)), dtype=int)
    return gelu[gelu_indices], scores[row_indices], valid[row_indices]


def normalize(numerator, valid, uniform_zero):
    numerator = np.where(valid, numerator, 0.0)
    denominator = numerator.sum(axis=-1, keepdims=True)
    if uniform_zero:
        return np.divide(numerator, denominator, out=valid / valid.sum(axis=-1, keepdims=True),
                         where=denominator != 0)
    return numerator / (denominator + 1e-8)


def setup(manifest, samples, repeats):
    verify(manifest)
    if manifest["period"] != PERIOD:
        raise ValueError(f"Expected coefficient period {PERIOD}")
    gelu, scores, valid = inputs(samples)
    rng = np.random.default_rng(2027)
    cases = []
    for operator in ("gelu", "softmax"):
        fit = manifest["selected_pair"][operator]
        if fit is None:
            continue
        method = manifest[f"{operator}_method"]
        coefficients = np.asarray(fit["coefficients"], dtype=np.float64)
        if coefficients.shape != (2 * fit["order"] + 1,) or not np.isfinite(coefficients).all():
            raise ValueError(f"Invalid coefficients for {operator}")
        x, mask = (gelu, None) if operator == "gelu" else (np.where(valid, scores, 0.0), valid)
        encoded = np.rint(SCALE * x).astype(np.int64)
        coarse = (activation if operator == "gelu" else numerator)(x, method)
        cifr = coarse + design(x, fit["order"]) @ coefficients
        divisor = 1
        if mask is None:
            exact = x * ndtr(x)
        else:
            max_sum = max(np.where(mask, q, 0).sum(axis=-1).max() for q in (coarse, cifr))
            divisor = 1 << max(0, math.ceil(math.log2(max(1.0, max_sum) / 16)))
            exact = probabilities(x, mask)
            coarse = normalize(coarse, mask, uniform_zero=method in ("2relu", "custom"))
            cifr = normalize(cifr, mask, uniform_zero=False)
        boundaries = np.array([-MODULUS-1, -MODULUS, -1, 0, 1, MODULUS-1, MODULUS, MODULUS+1,
                               np.iinfo(np.int64).min, np.iinfo(np.int64).max], dtype=np.int64)
        cases.append({
            "operator": operator, "method": method, "shape": list(x.shape), "order": fit["order"],
            "mask": None if mask is None else torch.from_numpy(mask.astype(np.int64)),
            "compared": np.ones(x.shape, dtype=bool) if mask is None else mask,
            "normalization_divisor": divisor,
            "coarse": coarse, "cifr": cifr, "exact": exact,
            "runs": [prepare(encoded, coefficients, rng) for _ in range(repeats)],
            "boundary": prepare(boundaries, coefficients, rng),
        })
    if not cases:
        raise ValueError("No selected residuals in coefficient manifest")
    return cases


def evaluate(x, residual, operator, method, valid, divisor):
    if operator == "gelu":
        base = activation(x, method)
        return base if residual is None else base + residual
    q = numerator(x, method)
    if residual is not None:
        q = q + residual
    scaled = (q * valid).div(divisor)
    total = scaled.sum(dim=-1, keepdim=True)
    zero = total.eq(0)
    safe = total + zero
    inverse = safe * 0 + 1 / 32
    for _ in range(NR_ITERS):
        inverse = inverse * (2 - safe * inverse)
    output = scaled * inverse
    if method in ("2relu", "custom") and residual is None:
        output = output + zero * (valid / valid.sum(dim=-1, keepdim=True))
    return output


def observe(network, run):
    network.barrier()
    network.reset_communication_stats()
    start = time.perf_counter()
    result = run()
    wall = time.perf_counter() - start
    stats = network.get_communication_stats().copy()
    return result, {"rounds": stats["rounds"], "bytes_sent_plus_received": stats["bytes"],
                    "communication_seconds": stats["time"], "wall_seconds": wall}


def deviations(value, floating, exact, compared):
    fixed = np.abs(value - floating)[compared]
    approx = np.abs(floating - exact)[compared]
    end = np.abs(value - exact)[compared]
    return {
        "fixed_vs_float_mae": float(fixed.mean()), "fixed_vs_float_max_abs": float(fixed.max()),
        "float_vs_exact_mae": float(approx.mean()), "fixed_vs_exact_mae": float(end.mean()),
    }


def summarize(trials):
    return {
        "max_rounds_per_party": max(stats["rounds"] for stats in trials),
        "max_bytes_sent_plus_received_per_party": max(stats["bytes_sent_plus_received"] for stats in trials),
        "median_communication_seconds": float(np.median([stats["communication_seconds"] for stats in trials])),
        "median_wall_seconds": float(np.median([stats["wall_seconds"] for stats in trials])),
    }


@crypten.mpc.run_multiprocess(world_size=2)
def worker(cases):
    cfg.communicator.verbose = True
    network = communicator.get()
    rank = network.get_rank()
    result = {}
    for case in cases:
        operator, method = case["operator"], case["method"]
        variant_reports = {}
        mask = case["mask"]
        bound = case["boundary"]
        word, stats = observe(network, lambda: share(bound, network, rank))
        opened = network.all_reduce(word).double().numpy() / SCALE**2
        error = float(np.abs(opened - bound["expected"]).max())
        if (stats["rounds"] != 1 or stats["bytes_sent_plus_received"] != 2 * opened.size * 8
                or error > bound["roundoff_bound"]):
            raise RuntimeError("Fourier residual failed its period-ring boundary or communication check")
        variant_reports["residual_boundary_check"] = {
            **stats, "max_abs_error": error, "error_bound": bound["roundoff_bound"],
        }
        for name in ("coarse", "cifr"):
            trials, errors = [], []
            row_errors, negative_entries = [], []
            for fixture in case["runs"]:
                x = MPCTensor.from_shares(fixture["x"][rank], precision=FRACTIONAL_BITS)

                def operation():
                    residual = None
                    if name == "cifr":
                        word = share(fixture, network, rank)
                        residual = MPCTensor.from_shares(word, precision=FRACTIONAL_BITS).div(SCALE)
                    return evaluate(x, residual, operator, method, mask, case["normalization_divisor"])

                output, stats = observe(network, operation)
                reconstructed = network.all_reduce(output.share).double().numpy() / SCALE
                errors.append(deviations(reconstructed, case[name], case["exact"], case["compared"]))
                trials.append(stats)
                if mask is not None:
                    row_errors.append(float(np.abs(reconstructed.sum(axis=-1) - 1).max()))
                    negative_entries.append(int((reconstructed[case["compared"]] < 0).sum()))
            variant_reports[name] = {
                **summarize(trials),
                **{key: max(e[key] for e in errors) for key in errors[0]},
            }
            if mask is not None:
                variant_reports[name].update(max_probability_sum_error=max(row_errors),
                                             max_negative_probability_entries=max(negative_entries))
        result[operator] = variant_reports
    return result


def benchmark(manifest, samples=None, repeats=5):
    torch.set_num_threads(1)
    cases = setup(manifest, samples, repeats)
    results = worker(cases)
    if results is None or len(results) != 2:
        raise RuntimeError("Both CrypTen workers must complete")
    source = Path(crypten.__file__).resolve().relative_to(VENDOR)
    return {
        "crypten": crypten.__version__, "crypten_source_under_vendor": str(source),
        "torch": torch.__version__, "parties": 2, "period": PERIOD, "fractional_bits": FRACTIONAL_BITS,
        "repeats": repeats, "sample_source": "offline fitting activations" if samples is not None else "synthetic",
        "scope": "operator only; Gloo CPU, simulated offline dealer; offline setup and result reveal excluded",
        "reciprocal_nr_iterations": NR_ITERS,
        "operators": [{key: case[key] for key in ("operator", "method", "order", "shape",
                                                   "normalization_divisor")} for case in cases],
        "rank_results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark CIFR operators with CrypTen.")
    parser.add_argument("--coefficients", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=Path, help="Optional NPZ with gelu, scores and valid arrays")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    samples = None
    if args.samples:
        with np.load(args.samples) as data:
            samples = [data[name] for name in ("gelu", "scores", "valid")]
    result = benchmark(json.loads(args.coefficients.read_text(encoding="utf-8")), samples, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, result)
    print(f"CrypTen operator report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
