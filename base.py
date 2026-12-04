from hashlib import sha256
from pathlib import Path

import numpy as np

SHIFT = 5


def gelu(x):
    """Return the custom pointwise GELU approximation."""
    raise NotImplementedError("Define gelu in base.py")


def softmax(x):
    """Return a finite, nonnegative Softmax numerator for each input."""
    raise NotImplementedError("Define softmax in base.py")


def relu(x):
    return x.clip(min=0) if isinstance(x, np.ndarray) else x.relu()


def square(x):
    return np.square(x) if isinstance(x, np.ndarray) else x.square()


def activation(x, method):
    if method == "quad":
        return square(x) * 0.125 + x * 0.25 + 0.5
    if method == "relu":
        return relu(x)
    if method == "custom":
        return gelu(x)
    raise ValueError(f"Unsupported coarse GELU: {method}")


def numerator(x, method):
    if method == "2quad":
        return square(x + SHIFT)
    if method == "2relu":
        return relu(x)
    if method == "custom":
        values = softmax(x)
        if isinstance(x, np.ndarray) and (not np.isfinite(values).all() or (values < 0).any()):
            raise ValueError("The custom Softmax numerator must be finite and nonnegative")
        return values
    raise ValueError(f"Unsupported coarse Softmax: {method}")


def stamp(fit):
    if "custom" in (fit["gelu_method"], fit["softmax_method"]):
        return sha256(Path(__file__).read_bytes()).hexdigest()
    return None


def verify(fit):
    if fit.get("base_sha256") != stamp(fit):
        raise ValueError("base.py differs from the coefficient manifest")
