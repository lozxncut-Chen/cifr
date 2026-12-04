# Toy experiments

Run from the repository root after following the [setup instructions](../README.md#setup).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# Check two-party FR at ordinary inputs, period boundaries, and signed int64 extremes
python -m toy.check_fr

# Measure GELU MAE and masked Softmax KL on synthetic inputs
python -m toy.fit --output results/toy/fit.json

# Measure two-party CPU rounds, bytes, timing, and fixed-point error for FR and GELU
python -m toy.cost --fits results/toy/fit.json --output results/toy/cost.json
```
