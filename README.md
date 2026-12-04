# CIFR

Fit a Fourier residual (FR) to a coarse GELU or attention Softmax approximation.
Compare the exact, coarse, and CIFR-corrected versions of a frozen BERT classifier.

## Setup

Run these commands from the repository root on Linux with Python 3.9.

```bash
python3.9 -m venv ~/.venvs/cifr
source ~/.venvs/cifr/bin/activate
python -m pip install -r requirements.txt -r mpc.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
```

For floating-point evaluation only, install `requirements.txt` and pass
`--skip-mpc` to `bench.py`. CrypTen is bundled for the two-party tests.

## Run the benchmarks

```bash
# Quick check on 8 validation examples per case
python bench.py --device cpu --smoke --output results/smoke

# Full RTE and MRPC validation sets
python bench.py --device cpu

# All four MRPC comparisons in floating point
python bench.py --task mrpc --device cpu --skip-mpc --output results/mrpc
```

The [bundled models and datasets](backend/README.md) cover RTE (accuracy) and
MRPC (positive-class F1). Each case replaces one operator, using Quad or ReLU
for GELU and 2Quad or 2ReLU for attention Softmax. To run a single comparison,
pass `--task mrpc --operator softmax --base relu` for 2ReLU Softmax.

| Output | What it measures or contains |
| --- | --- |
| `summary.json` | Exact, coarse, and CIFR validation scores for each benchmark case |
| `accuracy.json` | Floating-point accuracy, F1, MCC, GELU MAE, and Softmax KL where applicable |
| `coefficients.json` and `curves/` | Fitted order, bias, cosine and sine coefficients, and curves |
| `mpc.json` | Two-party CPU timing, communication rounds and bytes, and fixed-point error for individual operators |

Per-case files go under `<output>/<task>/<base>/<operator>/`.

## Fit your own approximation

```bash
python run.py \
  --checkpoint backend/mrpc --prior backend/mrpc/prior.jsonl \
  --test backend/mrpc/validation.parquet --gelu exact --softmax 2relu \
  --orders 4 8 --device cpu --output results/custom
```

Use `--gelu quad` or `relu`, and `--softmax 2quad` or `2relu`.
Use `exact` to keep an operator unchanged. To supply your own coarse function,
edit [base.py](base.py) and select `custom`.

## Check fixed-point correctness
```bash
python -m toy.check_fr
```

This compares two-party Q32 and Q16 FR outputs with a floating-point reference
on ordinary inputs, period boundaries, and signed int64 extremes. See the
[toy experiments](toy/README.md) for approximation error and CrypTen cost tests.
