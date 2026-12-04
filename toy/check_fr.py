"""Compare the two-party fixed-point Fourier residual with a scalar reference."""

import argparse
import math

import numpy as np
import torch

from efficiency.bench import MPCTensor, communicator, crypten
from efficiency.protocol import FRACTIONAL_BITS, MODULUS, SCALE, prepare, share


def reference(word, coefficients):
    angle = math.tau * (int(word) % MODULUS) / MODULUS
    order = (len(coefficients) - 1) // 2
    return coefficients[0] + sum(
        coefficients[k] * math.cos(k * angle) + coefficients[order + k] * math.sin(k * angle)
        for k in range(1, order + 1)
    )


@crypten.mpc.run_multiprocess(world_size=2)
def worker(cases):
    network = communicator.get()
    rank = network.get_rank()
    errors = []
    for fixture, expected in cases:
        word = share(fixture, network, rank)
        residual = MPCTensor.from_shares(word, precision=FRACTIONAL_BITS).div(SCALE)
        q32 = network.all_reduce(word).double().numpy() / SCALE**2
        q16 = network.all_reduce(residual.share).double().numpy() / SCALE
        errors.append((
            float(np.max(np.abs(q32 - expected))),
            float(np.max(np.abs(q16 - q32))),
            float(np.max(np.abs(q16 - expected))),
        ))
    return errors


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(2027)
    limits = np.iinfo(np.int64)
    grid = np.arange(-48, 49, dtype=np.int64) * (MODULUS // 32)
    boundaries = np.array([-MODULUS, 0, MODULUS])[:, None] + np.array([-1, 0, 1])
    extremes = np.array([limits.min, limits.min + 1, limits.max - 1, limits.max], dtype=np.int64)
    encoded = np.unique(np.concatenate((grid, boundaries.ravel(), extremes)))

    coefficients = [np.array([0.123456789]), np.array([-0.0371, 0.1873, -0.0217, 0.0829, -0.1139])]
    cases = [
        (prepare(encoded, coef, rng), np.array([reference(word, coef) for word in encoded]))
        for coef in coefficients
    ]
    ranks = worker(cases)
    if ranks is None or len(ranks) != 2:
        raise RuntimeError("Both CrypTen workers must complete")
    # Each party truncates one signed share. Without a signed-sum wrap,
    # the two discarded fractions are bounded by two Q16 units in total.
    truncation_bound = 2 / SCALE
    for coef, (q32_error, truncation_error, q16_error) in zip(coefficients, ranks[0]):
        order = (len(coef) - 1) // 2
        # Account for both Q16 factor roundings and the Q32 bias rounding.
        q32_bound = (order + np.abs(coef[1:]).sum()) / SCALE + (order + 1) / SCALE**2
        if not (q32_error <= q32_bound and truncation_error <= truncation_bound):
            raise AssertionError(
                f"K={order}: Q32 error {q32_error:.3e} (bound {q32_bound:.3e}), "
                f"Q32->Q16 error {truncation_error:.3e} (bound {truncation_bound:.3e})"
            )
        print(
            f"PASS K={order}, {encoded.size} inputs: Q32 vs reference {q32_error:.3e}, "
            f"Q32->Q16 {truncation_error:.3e}, Q16 vs reference {q16_error:.3e}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
