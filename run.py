import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import transformers

from accuracy.score import evaluate
from backend.bert import Bert
from backend.data import digest, fingerprint, read, write
from base import stamp, verify
from calibration.fourier import GELU_INTERVAL, PERIOD, SCHEMA, SOFTMAX_INTERVAL
from calibration.select import calibrate


def identity(row, normalized=False):
    sentences = (row["sentence1"], row.get("sentence2"))
    if normalized:
        sentences = sorted(" ".join(s.split()).casefold() for s in sentences if s is not None)
    text = json.dumps(sentences, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def load(spec, checkpoint, device, max_length, batch_size):
    if spec is None:
        factory, checksum = Bert, fingerprint(checkpoint)
    else:
        module, attribute = spec.split(":", 1)
        factory = getattr(importlib.import_module(module), attribute)
        fingerprinter = getattr(factory, "fingerprint", None) or factory.checkpoint_digest
        checksum = fingerprinter(checkpoint)
    engine = factory(checkpoint, device, max_length, batch_size)
    runtime = {
        "backend": spec or "bert", "torch": torch.__version__, "transformers": transformers.__version__,
        "numpy": np.__version__, "checkpoint": str(checkpoint), "checkpoint_sha256": checksum,
        "max_length": max_length, "batch_size": batch_size, "device": device,
    }
    return engine, runtime


def run(engine, runtime, *, coefficients, prior_path=None, test_path=None, report=None,
        curves=None, mpc=None, fit_count=None, gelu="quad", softmax="2quad",
        orders=(4, 8, 12, 16), seed=2027, prior_limit=None, test_limit=None,
        gelu_interval=GELU_INTERVAL, softmax_interval=SOFTMAX_INTERVAL, selection_path=None):
    if selection_path is not None and prior_path is None:
        raise ValueError("--selection requires --prior")
    paths = [path.resolve() for path in (prior_path, selection_path, test_path, coefficients, report, mpc)
             if path]
    if len(paths) != len(set(paths)):
        raise ValueError("Use distinct paths for input and output files")
    prior = read(prior_path) if prior_path else None
    test = read(test_path) if test_path else None
    samples = None
    if prior is not None:
        prior = prior[:prior_limit]
        prior_ids = {identity(row, normalized=True) for row in prior}
        test_ids = {identity(row, normalized=True) for row in test or ()}
        if prior_ids & test_ids:
            raise ValueError("Prior and held-out sets share text examples")
        n_fit = fit_count if fit_count is not None else 5 * len(prior) // 8
        if not 0 < n_fit <= len(prior) or (selection_path is None and n_fit == len(prior)):
            raise ValueError("--fit-count must leave at least one fitting and one selection example")
        if gelu == softmax == "exact":
            raise ValueError("Select at least one coarse operator to calibrate")
        orders = sorted(set(orders))
        selection = prior[n_fit:]
        if selection_path is not None:
            selection = read(selection_path)
            selection_ids = {identity(row, normalized=True) for row in selection}
            if selection_ids & (prior_ids | test_ids):
                raise ValueError("The development set must be disjoint from the prior and held-out sets")
        sample_options = {"attention_seed": seed} if runtime["backend"] == "bert" and softmax != "exact" else {}
        _, *samples = engine.forward(prior[:n_fit], rng=np.random.default_rng(seed), **sample_options)
        fit = calibrate(engine, prior[:n_fit], selection, gelu, softmax, orders, seed,
                        samples=samples, gelu_interval=gelu_interval, softmax_interval=softmax_interval)
        if selection_path is not None:
            fit.update(selection_sha256=digest(selection_path),
                       selection_text_sha256=sorted(selection_ids))
        fit.update(prior_sha256=digest(prior_path), prior_text_sha256=sorted(prior_ids),
                   normalized_text_identity=True, **runtime)
        if "custom" in (gelu, softmax):
            fit["base_sha256"] = stamp(fit)
        coefficients.parent.mkdir(parents=True, exist_ok=True)
        write(coefficients, fit)
    else:
        fit = json.loads(coefficients.read_text(encoding="utf-8"))
        if fit["schema"] != SCHEMA or fit["period"] != PERIOD:
            raise ValueError("Unsupported coefficient schema or period")
        verify(fit)
        for field in ("checkpoint_sha256", "max_length"):
            if fit[field] != runtime[field]:
                raise ValueError(f"{field} differs from the coefficient manifest")
        if fit.get("backend", "bert") != runtime["backend"]:
            raise ValueError("The backend differs from the coefficient manifest")
        if test is not None:
            normalized = fit.get("normalized_text_identity", fit.get("calibration") == "dev-f1")
            test_ids = {identity(row, normalized) for row in test}
            tuning_ids = set(fit.get("prior_text_sha256", ())) | set(fit.get("selection_text_sha256", ()))
            if test_ids & tuning_ids or digest(test_path) in (fit["prior_sha256"], fit.get("selection_sha256")):
                raise ValueError("Evaluation cannot use calibration or development examples")

    if curves is not None:
        from calibration.curve import export

        curves.mkdir(parents=True, exist_ok=True)
        export(fit, curves)
    comparison = None
    if test is not None:
        comparison = evaluate(engine, test[:test_limit], fit)
        comparison.update(runtime=runtime, coefficient_file=str(coefficients),
                          coefficients_sha256=digest(coefficients), test_sha256=digest(test_path))
        report.parent.mkdir(parents=True, exist_ok=True)
        write(report, comparison)
    if mpc is not None:
        mpc.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "efficiency.bench",
                   "--coefficients", str(coefficients.resolve()), "--output", str(mpc.resolve())]
        with tempfile.TemporaryDirectory(dir=mpc.parent) as workdir:
            if samples is not None:
                sample_path = Path(workdir).resolve() / "samples.npz"
                np.savez(sample_path, gelu=samples[0], scores=samples[1], valid=samples[2])
                command += ["--samples", str(sample_path)]
            subprocess.run(command, cwd=Path(__file__).resolve().parent, check=True, timeout=300)
    return comparison


def options(parser, default_orders=(4, 8, 12, 16)):
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--orders", type=int, nargs="+", default=default_orders,
                        help="Candidate Fourier orders for calibration (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=2027)


def validate(parser, args):
    if min(*args.orders, args.batch_size, getattr(args, "max_length", 1)) < 1 or args.seed < 0:
        parser.error("Orders, length and batch size must be positive, and seed must be nonnegative")


def main():
    parser = argparse.ArgumentParser(description="Fit and evaluate CIFR on a frozen classifier.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--backend", help="Optional module:factory for a custom classification engine")
    parser.add_argument("--prior", type=Path, help="Calibration examples (JSONL or Parquet), disjoint from test data")
    parser.add_argument("--test", type=Path, help="Held-out examples with zero-based integer labels (JSONL or Parquet)")
    parser.add_argument("--fit-count", type=int, help="Fit on the first N prior examples")
    parser.add_argument("--selection", type=Path, help="Optional disjoint development set for selecting coefficients")
    parser.add_argument("--gelu", choices=("quad", "relu", "custom", "exact"), default="quad",
                        help="GELU approximation. Choose exact to keep GELU unchanged.")
    parser.add_argument("--softmax", choices=("2quad", "2relu", "custom", "exact"), default="2quad",
                        help="Attention Softmax approximation. Choose exact to keep Softmax unchanged.")
    parser.add_argument("--gelu-interval", type=float, nargs=2, default=GELU_INTERVAL)
    parser.add_argument("--softmax-interval", type=float, nargs=2, default=SOFTMAX_INTERVAL)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--output", type=Path, help="Directory for coefficients, curves and reports")
    parser.add_argument("--coefficients", type=Path, help="Write when fitting, read for evaluation-only")
    parser.add_argument("--report", type=Path, help="Held-out evaluation report path")
    parser.add_argument("--curves", type=Path, help="Export selected residuals as SVG and CSV here")
    parser.add_argument("--mpc", action="store_true", help="Also benchmark the individual operators with two-party CrypTen")
    options(parser)
    args = parser.parse_args()
    if args.selection is not None and args.prior is None:
        parser.error("--selection requires --prior")
    if args.prior is None and args.test is None and not (args.curves or args.mpc):
        parser.error("Supply --prior, --test, or a coefficient replay with --curves or --mpc")
    validate(parser, args)
    for interval in (args.gelu_interval, args.softmax_interval):
        if not np.isfinite(interval).all() or interval[0] >= interval[1]:
            parser.error("Calibration intervals require two increasing finite endpoints")
    if args.backend is not None and ":" not in args.backend:
        parser.error("Use --backend module:factory")
    if args.output:
        args.coefficients = args.coefficients or args.output / "coefficients.json"
        args.curves = args.curves or args.output / "curves"
        if args.test:
            args.report = args.report or args.output / "accuracy.json"
    if args.coefficients is None or (args.test is None) != (args.report is None):
        parser.error("Provide --coefficients and match --test with --report, or use --output")
    mpc = (args.output or args.coefficients.parent) / "mpc.json" if args.mpc else None
    engine, runtime = load(args.backend, args.checkpoint, args.device, args.max_length, args.batch_size)
    run(engine, runtime, coefficients=args.coefficients, prior_path=args.prior, test_path=args.test,
        report=args.report, curves=args.curves, mpc=mpc, fit_count=args.fit_count, gelu=args.gelu,
        softmax=args.softmax, orders=args.orders, seed=args.seed,
        gelu_interval=args.gelu_interval, softmax_interval=args.softmax_interval,
        selection_path=args.selection)


if __name__ == "__main__":
    main()
