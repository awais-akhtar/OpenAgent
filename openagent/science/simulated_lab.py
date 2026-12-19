"""A simulated laboratory: instruments and experiment runs in software.

No physical hardware is involved, and every result says so (``simulated``).
The instrument is a UV-Vis absorbance spectrophotometer measuring a dissolved
sample, modelled from the physics a real one obeys, so an experiment that
varies a condition produces data that varies the way a measurement would:

* Beer-Lambert law: absorbance A(lambda) = epsilon(lambda) * c * l.
* The absorption band is Gaussian; its centre shifts and it broadens with
  temperature (a thermochromic sample).
* The detector saturates: above ``DETECTOR_LIMIT`` absorbance units almost no
  light reaches it, so readings clip there and the measurement is flagged,
  as on a real instrument.
* Noise is Gaussian with a fixed seed per measurement, so a run is exactly
  reproducible from its recorded parameters.

Every condition of a run is checked against the instrument's safety envelope
before anything starts; a run with one unsafe condition is refused whole.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Mapping, Sequence
from openagent.infrastructure.util.hashing import sha256_hex

MODEL = "uv-vis-beer-lambert-thermochromic-v1"
INSTRUMENT = "Simulated UV-Vis spectrophotometer"
DETECTOR_LIMIT = 4.0  # absorbance units
PEAK_NM_AT_25C = 520.0
PEAK_SHIFT_NM_PER_C = 0.12
BAND_WIDTH_NM_AT_25C = 38.0
BAND_BROADENING_NM_PER_C = 0.05
MOLAR_ABSORPTIVITY = 0.25  # per mM per cm at the band centre
NOISE_ABSORBANCE = 0.002
MAX_CONDITIONS = 24


@dataclass(frozen=True)
class Limit:
    low: float
    high: float
    default: float
    unit: str
    description: str
    integer: bool = False


# The instrument's safety envelope. temperature_c is the cuvette holder's rated
# range; integration_ms bounds how long one measurement occupies the instrument.
LIMITS: dict[str, Limit] = {
    "concentration_mM": Limit(0.0, 100.0, 5.0, "mM", "Sample concentration"),
    "path_length_mm": Limit(1.0, 100.0, 10.0, "mm", "Cuvette path length"),
    "temperature_c": Limit(-20.0, 150.0, 25.0, "°C", "Sample temperature"),
    "wavelength_min": Limit(200.0, 2000.0, 400.0, "nm", "Scan start"),
    "wavelength_max": Limit(200.0, 2000.0, 700.0, "nm", "Scan end"),
    "points": Limit(2, 1001, 151, "", "Points per spectrum", integer=True),
    "integration_ms": Limit(
        0, 2000, 200, "ms", "Detector integration time per spectrum", integer=True
    ),
    "seed": Limit(0, 2**31 - 1, 0, "", "Noise seed", integer=True),
}


def envelope() -> list[dict[str, Any]]:
    """The safety envelope, for display next to the controls that use it."""
    return [
        {
            "name": name,
            "low": limit.low,
            "high": limit.high,
            "default": limit.default,
            "unit": limit.unit,
            "description": limit.description,
            "integer": limit.integer,
        }
        for name, limit in LIMITS.items()
    ]


def normalise(condition: Mapping[str, Any]) -> tuple[dict[str, float], list[str]]:
    """The condition with defaults filled in, and every way it leaves the safety envelope."""
    values: dict[str, float] = {}
    problems: list[str] = []
    unknown = sorted(set(condition) - set(LIMITS))
    if unknown:
        problems.append(
            f"unknown setting{'s' if len(unknown) > 1 else ''}: {', '.join(unknown)}"
        )
    for name, limit in LIMITS.items():
        raw = condition.get(name, limit.default)
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            problems.append(f"{name} must be a number")
            continue
        if isinstance(raw, bool) or not math.isfinite(value):
            problems.append(f"{name} must be a finite number")
            continue
        if limit.integer and value != int(value):
            problems.append(f"{name} must be a whole number")
            continue
        if not limit.low <= value <= limit.high:
            problems.append(
                f"{name}={value:g} is outside the safe range {limit.low:g}–{limit.high:g} {limit.unit}".rstrip()
            )
            continue
        values[name] = int(value) if limit.integer else value
    if not problems and values["wavelength_min"] >= values["wavelength_max"]:
        problems.append("wavelength_min must be below wavelength_max")
    return values, problems


def validate_plan(
    conditions: Sequence[Mapping[str, Any]], fixed: Mapping[str, Any]
) -> list[dict[str, float]]:
    """Every condition merged with the fixed settings and normalised; raises ValueError naming each violation."""
    if not conditions:
        raise ValueError("An experiment needs at least one condition.")
    if len(conditions) > MAX_CONDITIONS:
        raise ValueError(f"An experiment may have at most {MAX_CONDITIONS} conditions.")
    plan, violations = [], []
    for index, condition in enumerate(conditions, 1):
        if not isinstance(condition, Mapping):
            violations.append(f"condition {index} is not an object")
            continue
        values, problems = normalise({**fixed, **condition})
        violations.extend(f"condition {index}: {problem}" for problem in problems)
        plan.append(values)
    if violations:
        raise ValueError(
            "Refused by the instrument's safety limits: " + "; ".join(violations)
        )
    return plan


def measure(settings: Mapping[str, float]) -> dict[str, Any]:
    """One simulated absorbance spectrum for normalised *settings*."""
    temperature = settings["temperature_c"]
    centre = PEAK_NM_AT_25C + PEAK_SHIFT_NM_PER_C * (temperature - 25.0)
    width = BAND_WIDTH_NM_AT_25C + BAND_BROADENING_NM_PER_C * (temperature - 25.0)
    path_cm = settings["path_length_mm"] / 10.0
    points = int(settings["points"])
    low, high = settings["wavelength_min"], settings["wavelength_max"]
    noise = random.Random(int(settings["seed"]))
    wavelengths, absorbance = [], []
    for index in range(points):
        wavelength = low + (high - low) * index / (points - 1)
        true = (
            MOLAR_ABSORPTIVITY
            * math.exp(-0.5 * ((wavelength - centre) / width) ** 2)
            * settings["concentration_mM"]
            * path_cm
        )
        observed = min(DETECTOR_LIMIT, true + noise.gauss(0.0, NOISE_ABSORBANCE))
        wavelengths.append(round(wavelength, 3))
        absorbance.append(round(observed, 5))
    peak = max(range(points), key=absorbance.__getitem__)
    return {
        "wavelengths_nm": wavelengths,
        "absorbance": absorbance,
        "peak_wavelength_nm": wavelengths[peak],
        "peak_absorbance": absorbance[peak],
        "saturated": absorbance[peak] >= DETECTOR_LIMIT,
    }


def _fit(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float] | None:
    """Least-squares line through (xs, ys) with its R²; None when xs do not vary."""
    count = len(xs)
    mean_x, mean_y = sum(xs) / count, sum(ys) / count
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if count < 2 or sxx == 0:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sxx
    intercept = mean_y - slope * mean_x
    total = sum((y - mean_y) ** 2 for y in ys)
    residual = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    return {
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "r_squared": round(1.0 - residual / total, 6) if total else 1.0,
    }


def analyse(
    plan: Sequence[Mapping[str, float]], measurements: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """How the peak responds to each setting the run varied."""
    done = plan[: len(measurements)]
    varied = [
        name
        for name in LIMITS
        if name != "seed" and len({condition[name] for condition in done}) > 1
    ]
    trends = []
    for name in varied:
        xs = [condition[name] for condition in done]
        unsaturated = [(x, m) for x, m in zip(xs, measurements) if not m["saturated"]]
        trend: dict[str, Any] = {"variable": name}
        for key in ("peak_absorbance", "peak_wavelength_nm"):
            fit = (
                _fit([x for x, _ in unsaturated], [m[key] for _, m in unsaturated])
                if len(unsaturated) >= 2
                else None
            )
            if fit:
                trend[key] = fit
        trends.append(trend)
    findings = []
    for trend in trends:
        fit = trend.get("peak_absorbance")
        if trend["variable"] in {"concentration_mM", "path_length_mm"} and fit:
            linear = fit["r_squared"] >= 0.99
            findings.append(
                f"Peak absorbance vs {trend['variable']}: R² {fit['r_squared']:.4f} "
                f"({'linear, consistent with Beer-Lambert' if linear else 'not linear'})."
            )
        shift = trend.get("peak_wavelength_nm")
        if trend["variable"] == "temperature_c" and shift:
            findings.append(f"Peak shifts {shift['slope']:+.3f} nm per °C.")
    saturated = [
        index + 1 for index, item in enumerate(measurements) if item["saturated"]
    ]
    if saturated:
        findings.append(
            f"Detector saturated at condition{'s' if len(saturated) > 1 else ''} {', '.join(map(str, saturated))}; "
            "those readings are excluded from the fits. Dilute the sample or use a shorter path."
        )
    return {
        "varied": varied,
        "trends": trends,
        "saturated_conditions": saturated,
        "findings": findings,
    }


def code_fingerprint() -> str:
    """SHA-256 of this module: which simulation code produced a result."""
    return sha256_hex(Path(__file__).read_bytes())


def run_experiment(
    plan: Sequence[Mapping[str, float]],
    *,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[int, str], None] = lambda _percent, _message: None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Measure each validated condition in order.

    Cancellation is checked before each measurement, including the first; the
    measurements already taken are kept and analysed. Each measurement takes
    its integration time, as the instrument would.
    """
    started = time.time()
    measurements: list[dict[str, Any]] = []
    status = "completed"
    for index, settings in enumerate(plan):
        if cancelled():
            status = "cancelled"
            break
        progress(
            int(100 * index / len(plan)),
            f"Measuring condition {index + 1} of {len(plan)}.",
        )
        sleep(settings["integration_ms"] / 1000.0)
        measurements.append(
            {"condition": index + 1, "settings": dict(settings), **measure(settings)}
        )
    return {
        "status": status,
        "simulated": True,
        "instrument": INSTRUMENT,
        "model": MODEL,
        "code_sha256": code_fingerprint(),
        "planned_conditions": len(plan),
        "measured_conditions": len(measurements),
        "measurements": measurements,
        "analysis": analyse(plan, measurements),
        "duration_seconds": round(time.time() - started, 3),
    }
