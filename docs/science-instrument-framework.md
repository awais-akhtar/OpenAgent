# Science Instrument Framework

This document describes the instrument interfaces implemented in `openagent/science/instruments.py` and `openagent/science/simulated_lab.py`. Every bundled device is a software simulation; the repository includes no physical-hardware driver. The abstractions provide a place to add drivers subject to the same checks.

## Layers

1. Code validation. `validate_instrument_code(code, allowed_instruments)` applies the same AST policy as the Python runner (`execution_policy_violations`: blocked imports and calls such as `os`, `subprocess`, `__import__`, `open`). It also extracts every `registry.get_instrument("<id>")` reference by regular expression and flags any id outside the allowed list. It returns `valid`, `violations` and `referenced_instruments`. The regular expression sees only string-literal ids; an id built at run time is not detected.
2. Execution. Approved scripts run in the bounded subprocess described in [Scientific Agents](science/scientific-agents.md). That runner is not a sandbox.
3. Instrument access. `InstrumentRegistry` mediates every call.

Code generated for instrument workflows is not executed automatically. The `/api/science/execute` route requires `approved: true`.

## Instrument interface

An `Instrument` provides `instrument_id`, `model`, `serial_number`, `validate()` and `execute_bounded(method, parameters, *, timeout_seconds=30.0, approval_token=None)`.

`validate()` returns an `InstrumentValidation` with `valid`, a status (`available`, `simulated`, `unavailable`, `error`, `not_supported`), errors, warnings, the capability list, identity, model and serial number. An `InstrumentCapability` has a name, description, `requires_approval`, `required_scope` and `safety_critical`.

`execute_bounded` has a `timeout_seconds` parameter, but the bundled instruments do not enforce it; their operations return immediately. An implementation that talks to a device must enforce its own timeout.

## Registry

`InstrumentRegistry.register(instrument, approval_validator=None)` stores the instrument under its id. `execute_method(instrument_id, method, parameters, approval_token=None)` does the following, in order:

1. Raises `ValueError` for an unknown instrument.
2. Calls `validate()` and raises `RuntimeError` if the instrument is not valid.
3. Raises `ValueError` if the method is not among the declared capabilities.
4. For a capability with `requires_approval`: raises if no token is given, if no approval validator is registered for that instrument, or if the validator returns false.
5. Calls `execute_bounded`.

`required_scope` and `safety_critical` are declared and returned in validation results, but the registry does not check scopes. Authorisation of the user is the caller's job; the registry checks only the token through the validator callback the integrator supplies. A deployment must provide a real validator; the token format is not defined by OpenAgent.

## Bundled simulated instruments

| Instrument | Methods | Behaviour |
|---|---|---|
| `CameraInstrument` (`camera_<id>`) | `capture`; `record` (approval) | `capture` returns a deterministic gradient image, `width` and `height` 1 to 128, `exposure_ms` 0.1 to 1000. `record` returns a stub with duration 0. |
| `SpectrographInstrument` (`spectrograph_<id>`) | `measure`; `calibrate` (approval, scope `science:admin`) | `measure` returns a Gaussian peak at 550 nm with sigma 65 nm over `wavelength_min` to `wavelength_max` (within 200 to 2000 nm), `points` 2 to 1001. `calibrate` returns a stub. |

Results carry `simulated: true`, a model name, and an id derived from a hash of the settings. `validate()` always reports status `simulated`.

`POST /api/science/simulate` runs one of these instruments (`instrument` is `spectrograph` or `camera`) and stores the result as a context event of type `scientific_simulated_measurement`. `POST /api/science/simulations/queue` runs the same measurement through the job queue; `.../simulations/cancel`, `GET .../simulations` and `GET .../simulations/job` manage queued runs. A queued job records its result once per job id and discards it if the job was cancelled or lost its lease.

## Simulated laboratory

`simulated_lab.py` models a UV-Vis absorbance spectrophotometer measuring a dissolved sample (`uv-vis-beer-lambert-thermochromic-v1`). It exists to give experiment-planning code something that responds to its choices the way a measurement would.

- Absorbance follows the Beer-Lambert law: `A = epsilon(lambda) c l`, with a peak molar absorptivity of 0.25 per mM per cm and a Gaussian band.
- The band centre is 520 nm at 25 C and shifts by 0.12 nm per C. Its width is 38 nm at 25 C and grows by 0.05 nm per C.
- The detector saturates at 4.0 absorbance units; readings clip there and the measurement is flagged `saturated`.
- Noise is Gaussian with standard deviation 0.002 absorbance units, seeded per condition, so a run is reproducible from its parameters.

The safety envelope is evaluated for every condition before a run begins. If any condition violates a limit, the entire run is refused. The implemented limits are: concentration 0 to 100 mM, path length 1 to 100 mm, temperature -20 to 150 C, wavelengths 200 to 2000 nm, 2 to 1001 points, integration 0 to 2000 ms, at most 24 conditions per run. Unknown setting names are rejected.

After the run, `analyse` fits least-squares lines of peak absorbance and peak position against each setting that was varied, skipping saturated points, and reports R-squared. A linear fit with R-squared of at least 0.99 against concentration or path length is described as consistent with Beer-Lambert. The result records a SHA-256 of the simulation module as `code_sha256`. Cancellation is checked before each measurement; completed measurements are kept.

Routes: `GET /api/science/lab` (envelope and model), `POST /api/science/experiments/run`, `GET /api/science/experiments/runs`, `GET .../runs/job`, `POST .../runs/cancel`.

## Adding an instrument

A driver implementation should subclass `Instrument` and declare its capabilities accurately. Capabilities that move, heat or energise equipment should set `safety_critical` and `requires_approval`. The driver must validate every parameter against fixed bounds inside `execute_bounded`, enforce a timeout and register with an approval validator. The registry does not make an unsafe driver safe; parameter bounds must be enforced by the driver.

## Tests

```powershell
.venv\Scripts\python.exe -m unittest tests.science.test_science_simulated_lab -v
```
