import argparse
from pathlib import Path

from backend.data import digest, write
from run import load, options, run, validate

ROOT = Path(__file__).resolve().parent
TASKS = {
    "rte": ("accuracy", "ddf0e12028548afd3e4a5ca3bb1b2592bd96e99c3132c0a6b6964167bf9945ab"),
    "mrpc": ("f1", "7ec5b97737f2880046a91bc6b11e12a6a61c798aa4ff3472d73ed6129b85de6d"),
}
BASES = {
    "quad": {"gelu": "quad", "softmax": "2quad"},
    "relu": {"gelu": "relu", "softmax": "2relu"},
}
OPERATORS = ("gelu", "softmax")


def main():
    parser = argparse.ArgumentParser(description="Compare exact, coarse, and CIFR operators on RTE and MRPC.")
    parser.add_argument("--task", choices=TASKS, nargs="+", default=tuple(TASKS))
    parser.add_argument("--operator", choices=OPERATORS, nargs="+", default=OPERATORS)
    parser.add_argument("--base", choices=BASES, nargs="+", default=tuple(BASES),
                        help="Approximation family. For Softmax, quad means 2Quad and relu means 2ReLU.")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="Report directory (default: results)")
    parser.add_argument("--skip-mpc", action="store_true", help="Skip the two-party operator benchmark")
    parser.add_argument("--smoke", action="store_true", help="Use 8 calibration rows, 8 validation rows, and Fourier order 4")
    options(parser)
    args = parser.parse_args()
    validate(parser, args)
    summary = []
    for task in dict.fromkeys(args.task):
        metric, expected = TASKS[task]
        checkpoint = ROOT / "backend" / task
        weights = checkpoint / "model.safetensors"
        if not weights.is_file() or digest(weights) != expected:
            parser.error(f"Expected pinned {task.upper()} weights at {weights}. See backend/README.md")
        engine, runtime = load(None, checkpoint, args.device, 256, args.batch_size)
        runtime.update(task=task, evaluation_split="GLUE validation", smoke=args.smoke)
        for base in dict.fromkeys(args.base):
            for operator in dict.fromkeys(args.operator):
                methods = dict.fromkeys(OPERATORS, "exact")
                method = BASES[base][operator]
                methods[operator] = method
                output = args.output / task / base / operator
                print(f"Benchmark {task.upper()} {operator} ({method})", flush=True)
                report = run(
                    engine, runtime, coefficients=output / "coefficients.json",
                    prior_path=checkpoint / "prior.jsonl", test_path=checkpoint / "validation.parquet",
                    report=output / "accuracy.json", curves=output / "curves",
                    mpc=None if args.skip_mpc else output / "mpc.json",
                    fit_count=5 if args.smoke else 40, **methods,
                    orders=(4,) if args.smoke else args.orders, seed=args.seed,
                    prior_limit=8 if args.smoke else None, test_limit=8 if args.smoke else None,
                )
                scores = report["end_to_end"]
                exact = scores["plaintext"][metric]
                coarse = scores[f"coarse_{operator}_only"][metric]
                corrected = scores[f"cifr_{operator}_only"][metric]
                summary.append({
                    "task": task, "base": base, "operator": operator, "method": method, "metric": metric,
                    "plaintext": exact, "coarse": coarse, "cifr": corrected,
                    "change": corrected - coarse, "n": scores["plaintext"]["total"],
                    "directory": str(output),
                })
        del engine
    write(args.output / "summary.json", {"smoke": args.smoke, "results": summary})
    for row in summary:
        print(f"{row['task'].upper()} {row['operator']} ({row['method']}) {row['metric']} "
              f"exact={row['plaintext']:.2%} coarse={row['coarse']:.2%} "
              f"CIFR={row['cifr']:.2%} change={100 * row['change']:+.2f} pp", flush=True)


if __name__ == "__main__":
    main()
