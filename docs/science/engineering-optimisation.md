# Engineering Optimisation

This page documents `EngineeringOptimizer` (`openagent/science/engineering/optimizer.py`), which searches a bounded design space for a low-objective design subject to stress, deflection and related constraints. Its intended use is low-dimensional screening. It is not a substitute for a calibrated optimisation package on noisy or high-dimensional problems.

```mermaid
flowchart LR
  Requirement[Engineering requirement] --> Variables[Variables and bounds]
  Variables --> Physics[Evaluator]
  Physics --> Search[Search method]
  Search --> Constraints[Constraint checks]
  Constraints -->|pass| Ranking[Feasible ranking]
  Constraints -->|fail| Search
  Ranking --> Report[Report with runtime and memory]
```

## Problem definition

A `DesignProblem` holds named variables with `(lower, upper)` bounds, an objective name (default `minimum_mass`), constraints, and an optional evaluator. Bounds must be finite, positive, and `upper > lower`. Without a custom evaluator the built-in model is a rectangular cantilever: stress `6 F L / (w h^2)`, tip deflection `F L^3 / (3 E I)` with `I = w h^3 / 12`, and mass using a density of 7850 kg/m^3. Defaults are load 1000 N, length 1 m, E = 200 GPa.

Constraints (`engineering/constraints.py`) include stress and deflection limits. The search score is the objective plus `1000 * max(1, |objective|)` times the summed relative constraint violation, so infeasible designs are ranked but a feasible design is preferred in practice. A design is reported `feasible` only if every constraint passes.

## Search methods

`iterations` must be between 1 and 50,000; the default is 800 and the seed is 19.

| Method | Implementation |
|---|---|
| `random` | Seeded uniform sampling. |
| `bayesian` | Standard-library Gaussian process with an RBF kernel and expected-improvement acquisition. |
| `differential_evolution`, `minimize` | SciPy, if installed. |

If SciPy is missing, the SciPy methods fall back to random search when `fallback_to_random` is true (the default). The result then carries `requested_method` and `method_note`, so the fallback is not reported as the requested method. With `fallback_to_random=False` the call raises.

### Bayesian method

The method starts with a seeded Latin-hypercube design of `max(3, 2d + 1)` points for `d` variables. Each later step fits a Gaussian process to the normalised coordinates (length scale `clip(0.65 / sqrt(d), 0.12, 0.4)`, jitter 1e-8). It scores a candidate pool of `max(256, 128 d)` points, which mixes points near the current best with points spread over the space, and evaluates the one with the highest expected improvement.

The Gaussian process is implemented in pure Python and refit at each step, so evaluation cost grows quickly. The evaluation budget is capped at 150 (`BAYESIAN_MAX_EVALUATIONS`) regardless of `iterations`; 150 evaluations take seconds, while a few hundred would take minutes. If the covariance matrix is singular at a step, that step uses the first candidate in the pool and the result records `fallback_used` and `fallback_evaluations`. The result reports the backend (`native-rbf-gaussian-process`), acquisition policy, initial and adaptive evaluation counts, improvement over the initial design, and pool size.

Runs are deterministic for a fixed seed and budget.

## Workflows

- Beam: a five-stage plan that minimises mass subject to stress and deflection limits.
- Bridge: an equivalent-girder screening optimisation. It reads density, Young's modulus, span, load, stress limit and deflection limit from project scientific memory when present and uses visible defaults otherwise. The report states that the result needs a code-certified structural model and is not a bridge design.
- Heat exchanger: generates and runs a Python search script, records runtime and memory, checks effectiveness and pressure-drop limits, and reports the selected candidate.

## Limits

- Evaluators are analytic or user-supplied; there is no finite-element coupling in this module.
- Benchmark output reports the method actually used, objective, feasibility and evaluation count.
