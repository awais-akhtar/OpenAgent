# Scientific Computing

This page documents the reference solver, two surrogate models and two placeholder interfaces in `openagent/science/computing/`. They allow agent workflows to compare lower-cost models with a numerical reference.

```mermaid
flowchart TD
  Problem[Heat equation] --> Solver[Finite-difference solver]
  Solver --> Dataset[Samples]
  Dataset --> Surrogate[Fourier ridge]
  Dataset --> DeepONet[DeepONet]
  Surrogate --> Benchmark[Error and timing comparison]
  DeepONet --> Benchmark
  Solver --> Benchmark
```

## Components

- `HeatEquation1D`: explicit finite differences for `u_t = alpha u_xx` on the unit interval with fixed endpoints. Defaults `alpha = 0.15`, `dt = 0.0008`. The constructor raises if `alpha dt / dx^2 > 0.5` (stability limit).
- `ScientificSurrogate`: Fourier-feature ridge regression, `modes` 1 to 128 (default 6), capped at half the sample length.
- `DeepONet`: branch and trunk network trained on heat-equation solutions (hidden width 48, 350 epochs by default). With PyTorch installed (`backend="auto"` or `"torch"`) it trains a PyTorch network under a scoped seed. Otherwise a NumPy random-feature variant is used, with fixed random hidden weights and a fitted linear readout. `backend="torch"` raises if PyTorch is absent.
- `FNO` and `PINN`: expose `fit` and `predict`, but both are constant-output mean baselines and say so in their `implementation` field. They are not Fourier neural operators or physics-informed networks.
- Environment discovery reports whether NumPy, SciPy, SymPy, pandas, Matplotlib and FEniCS are importable. `simulations/fenics_heat.py` is used only if FEniCS is present.

## Benchmark output

Each benchmark run reports RMSE, MAE, relative RMSE, R-squared, maximum error, solver time and surrogate inference time. Execution records also include attempts, tracebacks, code hashes and peak process memory. The test suite asserts held-out accuracy thresholds as well as the presence of metric fields.
