import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import ndtr

from base import activation
from calibration.fourier import PERIOD, design
from efficiency.bench import MPCTensor, cfg, communicator, crypten, deviations, observe, summarize
from efficiency.protocol import FRACTIONAL_BITS, SCALE, prepare, share


def setup(rows, count, repeats):
    rng = np.random.default_rng(2028)
    plain = rng.uniform(-PERIOD / 2, PERIOD / 2, count)
    encoded = np.rint(plain * SCALE).astype(np.int64)
    x = encoded / SCALE
    exact = x * ndtr(x)
    cases = []
    for row in rows:
        n, method = row["n"], row["method"]
        kernel = method == "fourier" and n > 0
        full = n in (0, 4, 16, 64) and (n or method != "fourier")
        if not (kernel or full):
            continue
        coef = np.array(row["coefficients"])
        baseline = np.zeros_like(x) if method == "fourier" else activation(x, method)
        floating = baseline + design(x, n) @ coef
        times, fixtures = [], []
        for _ in range(repeats):
            start = perf_counter()
            fixtures.append(prepare(encoded, coef, rng))
            times.append(perf_counter() - start)
        offline = sum(fixtures[0][key][0].numel() * 8 for key in ("mask", "u", "v"))
        cases.append(dict(n=n, method=method, kernel=kernel, full=full, fixtures=fixtures,
                          ideal=floating, exact=exact, prepare_seconds=float(np.median(times)),
                          offline_bytes_per_party=offline if n else 0))
    return cases


@crypten.mpc.run_multiprocess(world_size=2)
def worker(cases):
    cfg.communicator.verbose = True
    network = communicator.get()
    rank = network.get_rank()
    kernel, gelu = [], []
    for case in cases:
        n, method = case["n"], case["method"]
        if case["kernel"]:
            trials, errors = [], []
            for fixture in case["fixtures"]:
                word, stats = observe(network, lambda: share(fixture, network, rank))
                real = network.all_reduce(word).double().numpy() / SCALE**2
                error = np.abs(real - fixture["expected"])
                if error.max() > fixture["roundoff_bound"]:
                    raise RuntimeError(f"Rounding bound violated: N={n}")
                trials.append(stats)
                errors.append(float(error.mean()))
            kernel.append(dict(n=n, coefficients=2 * n + 1, **summarize(trials),
                               median_kernel_mae=float(np.median(errors)),
                               offline_bytes_per_party=case["offline_bytes_per_party"],
                               median_prepare_seconds=case["prepare_seconds"]))
        if case["full"]:
            trials, errors = [], []
            for fixture in case["fixtures"]:
                x = MPCTensor.from_shares(fixture["x"][rank], precision=FRACTIONAL_BITS)

                def operation():
                    correction = None
                    if n:
                        word = share(fixture, network, rank)
                        correction = MPCTensor.from_shares(word, precision=FRACTIONAL_BITS).div(SCALE)
                    if method == "fourier":
                        return correction
                    base = activation(x, method)
                    return base if correction is None else base + correction

                y, stats = observe(network, operation)
                real = network.all_reduce(y.share).double().numpy() / SCALE
                errors.append(deviations(real, case["ideal"], case["exact"], np.ones_like(real, dtype=bool)))
                trials.append(stats)
            gelu.append(dict(n=n, method=method, **summarize(trials),
                             **{key: max(e[key] for e in errors) for key in errors[0]}))
    return dict(kernel=kernel, gelu=gelu)


def main():
    parser = argparse.ArgumentParser(description="Measure two-party CrypTen cost for the FR kernel and GELU.")
    parser.add_argument("--fits", type=Path, default=Path("toy/results.json"),
                        help="Input JSON produced by toy.fit (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=Path("toy/cost.json"),
                        help="JSON file for communication, timing, and error (default: %(default)s)")
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.count < 1 or args.repeats < 1:
        parser.error("--count and --repeats must be positive")
    torch.set_num_threads(1)
    rows = json.loads(args.fits.read_text(encoding="utf-8"))["gelu_wide"]
    ranks = worker(setup(rows, args.count, args.repeats))
    if ranks is None or len(ranks) != 2:
        raise RuntimeError("Both CrypTen workers must complete")
    for report in ranks:
        for row in report["kernel"]:
            if (row["max_rounds_per_party"] != 1
                    or row["max_bytes_sent_plus_received_per_party"] != 16 * args.count
                    or row["offline_bytes_per_party"] != 8 * row["coefficients"] * args.count):
                raise RuntimeError("Unexpected Fourier-kernel communication or mask size")
    result = dict(count=args.count, repeats=args.repeats, fractional_bits=FRACTIONAL_BITS, period=PERIOD,
                  torch=torch.__version__, crypten=crypten.__version__,
                  scope="Two local Gloo parties, simulated offline dealer, input sharing and output reveal excluded",
                  ranks=ranks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
