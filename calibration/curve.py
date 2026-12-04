import csv

import matplotlib
import numpy as np
from scipy.special import ndtr

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from base import activation, numerator
from .fourier import PERIOD, design


def export(manifest, output):
    for operator in ("gelu", "softmax"):
        fit = manifest["selected_pair"][operator]
        if fit is None:
            continue
        method = manifest[f"{operator}_method"]
        lo, hi = manifest[f"{operator}_interval"]
        center = (lo + hi) / 2
        x = np.linspace(center - PERIOD / 2, center + PERIOD / 2, 1601)
        g = design(x, fit["order"]) @ fit["coefficients"]
        bias = fit["coefficients"][0]
        fourier = g - bias
        coarse = (activation if operator == "gelu" else numerator)(x, method)
        corrected = coarse + g
        path = output / f"{operator}_curve"
        header = ["input", "fr", "bias", "fr_plus_bias", "coarse", "coarse_plus_fr_plus_bias"]
        columns = [x, fourier, np.full_like(x, bias), g, coarse, corrected]
        if operator == "gelu":
            exact = x * ndtr(x)
            header.append("exact_gelu")
            columns.append(exact)
        with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(zip(*columns))
        fit_x = np.linspace(lo, hi, 801)
        base = (activation if operator == "gelu" else numerator)(fit_x, method)
        fit_corrected = base + design(fit_x, fit["order"]) @ fit["coefficients"]
        fig, (residual, comparison) = plt.subplots(2, 1, figsize=(6.2, 5.2), layout="constrained")
        residual.axvspan(lo, hi, color="#DFEBF3", label="Calibration interval")
        residual.plot(x, fourier, color="#175E8C", label="FR")
        residual.plot(x, g, "--", color="#656565", label="FR + bias")
        residual.set(xlabel="Operator input", ylabel="Fourier residual",
                     title=f"{operator.upper()} · {method} · K={fit['order']}")
        residual.legend(frameon=False)
        comparison.plot(fit_x, base, "--", color="#656565", label="Coarse")
        comparison.plot(fit_x, fit_corrected, color="#175E8C", label="Coarse + FR + bias")
        if operator == "gelu":
            comparison.plot(fit_x, fit_x * ndtr(fit_x), ":", color="#9D4224", label="Exact GELU")
        comparison.set(xlabel="Operator input",
                       ylabel="GELU output" if operator == "gelu" else "Attention numerator")
        comparison.legend(frameon=False)
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
