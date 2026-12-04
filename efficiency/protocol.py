import numpy as np
import torch

from calibration.fourier import PERIOD

FRACTIONAL_BITS = 16
SCALE = 1 << FRACTIONAL_BITS
MODULUS = SCALE * PERIOD


def split(values, rng):
    first = rng.bit_generator.random_raw(values.shape).view(np.int64)
    return torch.from_numpy(first), torch.from_numpy(values - first)


def prepare(encoded, coefficients, rng):
    order = (len(coefficients) - 1) // 2
    harmonics = np.arange(1, order + 1)
    bias = coefficients[0]
    alpha = coefficients[1:order + 1]
    gamma = coefficients[order + 1:]
    mask = rng.integers(0, MODULUS, size=encoded.shape, dtype=np.int64)
    phase = (2 * np.pi / MODULUS) * mask[..., None] * harmonics
    u = np.rint(SCALE * (alpha * np.cos(phase) + gamma * np.sin(phase))).astype(np.int64)
    v = np.rint(SCALE * (-alpha * np.sin(phase) + gamma * np.cos(phase))).astype(np.int64)
    x_phase = (2 * np.pi / MODULUS) * (encoded % MODULUS)[..., None] * harmonics
    return {
        "x": split(encoded, rng),
        "mask": split(mask, rng),
        "u": split(u, rng),
        "v": split(v, rng),
        "harmonics": torch.from_numpy(harmonics),
        "expected": bias + np.sum(alpha * np.cos(x_phase) + gamma * np.sin(x_phase), axis=-1),
        "bias": int(round(bias * SCALE**2)),
        "roundoff_bound": float(
            (order * (1 + 0.5 / SCALE) + np.sum(np.abs(alpha) + np.abs(gamma))) / SCALE
            + 0.5 / SCALE**2
        ),
    }


def share(fixture, network, rank):
    masked = (fixture["x"][rank] - fixture["mask"][rank]) % MODULUS
    delta = network.all_reduce(masked) % MODULUS
    phase = (2 * torch.pi / MODULUS) * delta.double().unsqueeze(-1) * fixture["harmonics"]
    cosine = (phase.cos() * SCALE).round().long()
    sine = (phase.sin() * SCALE).round().long()
    result = (cosine * fixture["u"][rank] + sine * fixture["v"][rank]).sum(dim=-1)
    if rank == 0:
        result += fixture["bias"]
    return result
