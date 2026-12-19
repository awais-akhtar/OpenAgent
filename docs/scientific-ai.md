# Scientific AI

This overview describes the local numerical, engineering and materials workflows implemented in `openagent/science/`. The package uses the same agent registry, project store, audit log and model gateway as the rest of OpenAgent; it does not introduce a separate runtime or database. Outputs provide material for review and do not establish experimental validity. Component methods and limitations are documented in [docs/science/](science/).

```mermaid
flowchart TD
  Goal[Question] --> Planner[Planner]
  Planner --> Agent[Scientific agent]
  Agent --> Router[Tool router]
  Router --> Compute[Solvers and surrogates]
  Router --> Engineering[Optimisation]
  Router --> Materials[Materials regression]
  Router --> Simulators[Simulator adapters]
  Agent --> Evidence[Memory and multimodal evidence]
  Compute --> Verify[Verification]
  Engineering --> Verify
  Materials --> Verify
  Simulators --> Verify
  Evidence --> Verify
  Verify --> Report[Report and audit record]
```

## Components

| Component | Behaviour | Page |
|---|---|---|
| `ScientificAgent`, `ScientificPlanner` | Turns a goal into a typed plan, runs the matching workflow, verifies, reports. A local model may propose the plan as JSON; invalid output falls back to a deterministic planner. Workflows: scientific review, heat equation, beam optimisation, materials discovery, multimodal fusion. | [Scientific Agents](science/scientific-agents.md) |
| Computing | 1-D heat-equation solver, Fourier ridge surrogate, DeepONet. `FNO` and `PINN` are constant-output baselines, labelled as such. | [Scientific Computing](science/scientific-computing.md) |
| Engineering optimisation | Random, native Bayesian, SciPy differential evolution and minimise, with stress and deflection constraints. | [Engineering Optimisation](science/engineering-optimisation.md) |
| Multimodal context | Typed evidence from text, PDF, equations, CSV, images and simulation JSON. | [Multimodal Science](science/multimodal-science.md) |
| Verification | Finite-value, equation, unit, constraint, claim and citation checks independent of model wording. | [Scientific Verification](science/scientific-verification.md) |
| Materials | Ridge bootstrap ensemble on numeric tables; uncertainty-ranked next experiments. | [Materials Discovery](science/materials-discovery.md) |
| Instruments | Instrument profiles, simulated spectra, a simulated lab and run queue. | [Science Instrument Framework](science-instrument-framework.md) |

## Tool adapters

The implementation of `discover_scientific_tools()` checks whether the Python packages NumPy, SciPy, SymPy, pandas, Matplotlib and FEniCS are available, and whether the executables `foamRun` (OpenFOAM), `comsol` and `lmp` (LAMMPS) appear on `PATH`; discovery does not import the packages. The OpenFOAM, COMSOL and LAMMPS adapters run a configured executable with captured output and return code; an adapter reports `unavailable` until an executable is found. Nothing is installed or downloaded automatically. If FEniCS is absent, a caller may explicitly use a finite-difference fallback, which is labelled as such in the result.

## Scientific memory

`ScientificMemory` keeps records with a category, name, value, unit, source and timestamp (equations, units, datasets, assumptions, material properties, boundary conditions, earlier experiments). Search matches whole words against category, name and value. Before an engineering run, records such as density, Young's modulus, span, load, stress limit and deflection limit replace the defaults, and the report lists which values came from memory and which are defaults.

## Code execution and repair

The code runner records stdout, stderr, exit status, elapsed time, peak process memory, source hash and every attempt. On failure it captures the traceback, applies a deterministic repair where one exists, and may ask the configured model for revised code, which is accepted only if it compiles. It never invokes a shell or a remote provider. It is not a security sandbox; see [Scientific Agents](science/scientific-agents.md).

## Experiment planner

`ExperimentPlanner` ranks a candidate table against a goal and returns proposals with variables, rationale and priority. A project can supply its own scoring function. Engineering goals use five logged stages: gather parameters, generate the model, run the optimisation, evaluate equations and constraints, produce a profiled report.

## Routes

| Route | Purpose |
|---|---|
| `GET /api/science/status`, `/tools`, `/memory`, `/experiments`, `/executions` | Capabilities, discovered tools, memory, stored runs. |
| `GET /api/science/materials/datasets`, `/materials/catalog` | Stored datasets, public catalog metadata. |
| `POST /api/science/run` | Typed workflow from a goal. |
| `POST /api/science/multimodal` | Fuse local evidence. |
| `POST /api/science/experiments` | Rank experiments. |
| `POST /api/science/execute` | Run approved, bounded Python; requires `approved: true`; timeout clamped to 0.1 to 30 s, memory 32 to 16,384 MB. |
| `POST /api/science/memory` | Store a memory record. |
| `POST /api/science/materials/datasets`, `/materials/analyse` | Store a table; rank and propose experiments. |
| `POST /api/science/materials/catalog/import`, `/catalog/analyse` | Approved public-dataset import and analysis. |
| `POST /api/science/operators/deeponet`, `/engineering/optimize` | DeepONet fit and optimiser runs. |
| `POST /api/science/verify` | Independent checks. |
| `POST /api/science/simulate` | Configured simulator, or a labelled deterministic demonstration. |

The instrument, simulation-queue and lab routes are listed in [Science Instrument Framework](science-instrument-framework.md). The web UI groups the six areas under one navigation entry.

## Network and privacy

By default, calculations, evidence, intermediate results and reports remain on the machine. The science package does not browse, download models, call remote providers or send telemetry. Network access is limited to the following operations, each of which requires its per-request approval flag: public materials catalog downloads (`allow_external`, `license_accepted`), citation lookup (`external_citation_lookup_approved`), and image description by a remote OpenAI-compatible endpoint.

## Adding a capability

1. Implement it under the relevant `science` subpackage with serialisable inputs and outputs.
2. Add a verifier for every numerical claim that influences a decision.
3. Register it through `ScientificPlanner` and `ScientificToolRouter`.
4. Add deterministic tests and document optional dependencies.
