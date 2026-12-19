"""Routes scientific plans to local, testable tools."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence
import json
import math

from .computing.heat_equation import HeatEquation1D
from .materials.active_learning import ActiveLearner
from .materials.predictor import MaterialPropertyPredictor
from .planner import SciencePlan
from .verification.scientific_verifier import ScientificVerifier
from .execution import ScientificCodeRunner


class ScientificToolRouter:
    def __init__(self, *, repair: Callable[[str, str], str] | None = None) -> None:
        self.verifier = ScientificVerifier()
        self.repair = repair

    def execute(
        self, plan: SciencePlan, *, memory: Sequence[Mapping[str, Any]] = ()
    ) -> tuple[dict[str, Any], Any]:
        if plan.workflow == "heat_equation":
            solver = HeatEquation1D()
            initial = solver.initial_condition("sine")
            final = solver.solve(initial)
            energy_initial = solver.energy(initial)
            energy_final = solver.energy(final)
            constraints = [
                {
                    "name": "energy_decay",
                    "passed": energy_final <= energy_initial,
                    "value": energy_final,
                    "limit": energy_initial,
                }
            ]
            evidence = {
                "heat:initial-energy": {
                    "value": energy_initial,
                    "method": "discrete squared-energy sum",
                },
                "heat:final-energy": {
                    "value": energy_final,
                    "method": "discrete squared-energy sum",
                },
            }
            claims = [
                {
                    "id": "heat:energy-decay",
                    "text": "The discrete energy did not increase during the stable heat-equation run.",
                    "evidence_ids": ["heat:initial-energy", "heat:final-energy"],
                }
            ]
            output = {
                "solver": {
                    "points": solver.points,
                    "steps": solver.steps,
                    "alpha": solver.alpha,
                    "dt": solver.dt,
                },
                "initial": initial,
                "final": final,
                "energy_initial": energy_initial,
                "energy_final": energy_final,
                "constraints": constraints,
                "claims": claims,
                "evidence": evidence,
            }
            return output, self.verifier.verify(
                output, constraints=constraints, claims=claims, evidence=evidence
            )
        if plan.workflow == "beam_optimization":
            parameters = _engineering_parameters(memory, bridge=False)
            return self._run_engineering_script(
                _beam_script(parameters), parameters, workflow="beam_optimization"
            )
        if plan.workflow == "heat_exchanger_optimization":
            code = _heat_exchanger_script()
            execution = ScientificCodeRunner().run(code, retries=2, repair=self.repair)
            if execution.status != "completed":
                output = {
                    "status": "failed",
                    "execution": execution.to_dict(),
                    "generated_code": code,
                }
                return output, self.verifier.verify(output)
            result = _script_result(execution, ("effectiveness", "pressure_drop_pa"))
            if result is None:
                output = {
                    "status": "failed",
                    "execution": execution.to_dict(),
                    "generated_code": code,
                    "error": _BAD_SCRIPT_OUTPUT,
                }
                return output, self.verifier.verify(output)
            constraints = [
                {
                    "name": "effectiveness",
                    "passed": float(result["effectiveness"]) >= 0.75,
                },
                {
                    "name": "pressure_drop",
                    "passed": float(result["pressure_drop_pa"]) <= 45000.0,
                },
            ]
            output = {
                "status": "completed",
                "design": result,
                "constraints": constraints,
                "execution": execution.to_dict(),
                "generated_code": code,
                "units": {"area": "m2", "pressure_drop": "Pa", "temperature": "K"},
            }
            return output, self.verifier.verify(
                output, units=output["units"], constraints=constraints
            )
        if plan.workflow == "bridge_optimization":
            parameters = _engineering_parameters(memory, bridge=True)
            output, verification = self._run_engineering_script(
                _bridge_script(parameters), parameters, workflow="bridge_optimization"
            )
            output["limitations"] = [
                "This equivalent-girder screening model is not a code-certified bridge design. Validate load cases, connections, fatigue, buckling, dynamics, foundations, and the applicable design code before use."
            ]
            return output, verification
        if plan.workflow == "materials_discovery":
            records = [
                {"density": 7.8, "hardness": 220.0, "strength": 620.0},
                {"density": 7.4, "hardness": 180.0, "strength": 510.0},
                {"density": 8.1, "hardness": 260.0, "strength": 710.0},
            ]
            predictor = MaterialPropertyPredictor()
            fit = predictor.fit(records, target="strength")
            candidates = [
                {"density": 7.2, "hardness": 175.0},
                {"density": 7.7, "hardness": 235.0},
                {"density": 8.0, "hardness": 280.0},
            ]
            ranked = predictor.rank_candidates(candidates)
            next_experiment = ActiveLearner().select(predictor, candidates)
            output = {
                "fit": fit,
                "ranked_candidates": ranked,
                "next_experiment": next_experiment,
            }
            return output, self.verifier.verify(output)
        return {"plan": plan.to_dict()}, self.verifier.verify(plan.to_dict())

    def _run_engineering_script(
        self, code: str, parameters: dict[str, Any], *, workflow: str
    ) -> tuple[dict[str, Any], Any]:
        execution = ScientificCodeRunner().run(code, retries=2, repair=self.repair)
        if execution.status != "completed":
            output = {
                "status": "failed",
                "workflow": workflow,
                "execution": execution.to_dict(),
                "generated_code": code,
                "parameters": parameters,
            }
            return output, self.verifier.verify(output)
        result = _script_result(execution, ())
        if result is None or not _valid_engineering_result(result):
            output = {
                "status": "failed",
                "workflow": workflow,
                "execution": execution.to_dict(),
                "generated_code": code,
                "parameters": parameters,
                "error": _BAD_SCRIPT_OUTPUT,
            }
            return output, self.verifier.verify(output)
        constraints = list(result.get("constraints", []))
        equations = list(result.get("equations", []))
        output = {
            "status": "completed",
            "workflow": workflow,
            "design": result.get("design", {}),
            "metrics": result.get("metrics", {}),
            "constraints": constraints,
            "equations": equations,
            "parameters": parameters,
            "memory_used": parameters.get("memory_used", []),
            "execution": execution.to_dict(),
            "generated_code": code,
            "units": result.get("units", {}),
        }
        verification = self.verifier.verify(
            output, units=output["units"], constraints=constraints, equations=equations
        )
        return output, verification


_BAD_SCRIPT_OUTPUT = (
    "The generated script finished without printing its JSON result object."
)


def _script_result(execution: Any, required: Sequence[str]) -> dict[str, Any] | None:
    """The JSON object a generated script printed last, or None when it is missing, not an object, or lacks *required* numbers."""
    lines = execution.stdout.strip().splitlines()
    try:
        result = json.loads(lines[-1]) if lines else None
        if isinstance(result, dict):
            for key in required:
                value = result[key]
                if isinstance(value, bool) or not math.isfinite(float(value)):
                    return None
            return result
    except (ValueError, TypeError, KeyError, OverflowError):
        pass
    return None


def _valid_engineering_result(result: Mapping[str, Any]) -> bool:
    """Reject incomplete output before it can be reported as a completed design."""

    if not isinstance(result.get("design"), dict) or not result["design"]:
        return False
    if not isinstance(result.get("metrics"), dict) or not result["metrics"]:
        return False
    if not isinstance(result.get("constraints"), list) or not all(
        isinstance(item, dict) for item in result["constraints"]
    ):
        return False
    if any(item.get("passed") is not True for item in result["constraints"]):
        return False
    if not isinstance(result.get("equations"), list) or not all(
        isinstance(item, dict) for item in result["equations"]
    ):
        return False
    return isinstance(result.get("units"), dict) and bool(result["units"])


def _heat_exchanger_script() -> str:
    return """import json
import math

best = None
for tubes in range(20, 121, 5):
    area = tubes * math.pi * 0.019 * 2.5
    effectiveness = 1.0 - math.exp(-(8000.0 * area) / 42000.0)
    pressure_drop = 18000.0 + 1.8 * tubes * tubes
    mass = area * 2.4
    if effectiveness < 0.75 or pressure_drop > 45000.0:
        continue
    score = mass + pressure_drop / 10000.0
    candidate = {"tubes": tubes, "area_m2": area, "effectiveness": effectiveness, "pressure_drop_pa": pressure_drop, "estimated_mass_kg": mass, "score": score}
    if best is None or candidate["score"] < best["score"]:
        best = candidate

if best is None:
    raise RuntimeError("No feasible heat exchanger candidate was found")
print(json.dumps(best, sort_keys=True))
"""


_PRESSURE_UNITS = {"": 1.0, "Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "GPa": 1e9}
_LENGTH_UNITS = {"": 1.0, "m": 1.0, "cm": 0.01, "mm": 0.001, "km": 1000.0}
_UNIT_FACTORS: dict[str, dict[str, float]] = {
    "density": {"": 1.0, "kg/m3": 1.0, "g/cm3": 1000.0},
    "youngs_modulus": _PRESSURE_UNITS,
    "stress_limit": _PRESSURE_UNITS,
    "deflection_limit": _LENGTH_UNITS,
    "length": _LENGTH_UNITS,
    "load": {"": 1.0, "N": 1.0, "kN": 1e3, "MN": 1e6},
}


def _engineering_parameters(
    memory: Sequence[Mapping[str, Any]], *, bridge: bool
) -> dict[str, Any]:
    defaults = {
        "density": 7850.0,
        "youngs_modulus": 200e9,
        "stress_limit": 250e6,
        "deflection_limit": 0.005 if not bridge else 0.025,
        "length": 1.0 if not bridge else 20.0,
        "load": 1000.0 if not bridge else 500000.0,
    }
    aliases = {
        "density": ("density",),
        "youngs_modulus": ("young modulus", "youngs modulus", "elastic modulus"),
        "stress_limit": ("stress limit", "yield stress"),
        "deflection_limit": ("deflection limit",),
        "length": ("length", "span"),
        "load": ("load", "design load"),
    }
    used: list[dict[str, Any]] = []
    for record in memory:
        name = str(record.get("name", "")).strip().lower()
        for key, names in aliases.items():
            if name not in names:
                continue
            try:
                value = float(record.get("value"))
            except (TypeError, ValueError, OverflowError):
                continue
            unit = str(record.get("unit", "")).strip()
            factor = _UNIT_FACTORS[key].get(unit)
            value *= factor if factor is not None else float("nan")
            # A remembered parameter must be a positive, finite SI number: a zero or negative load,
            # span or limit would make the screening script report a nonsense design as feasible,
            # and a unit that is not understood must not be read as if it were SI.
            if not math.isfinite(value) or value <= 0:
                continue
            defaults[key] = value
            used.append(
                {
                    "name": record.get("name"),
                    "value": record.get("value"),
                    "unit": unit,
                    "source": record.get("source", "scientific-memory"),
                }
            )
    defaults["memory_used"] = used
    return defaults


def _beam_script(parameters: Mapping[str, Any]) -> str:
    config = json.dumps(
        {key: value for key, value in parameters.items() if key != "memory_used"},
        sort_keys=True,
    )
    return f"""import json
import math

p = json.loads({config!r})
best = None
for width_mm in range(10, 101, 2):
    for height_mm in range(20, 201, 2):
        width = width_mm / 1000.0
        height = height_mm / 1000.0
        inertia = width * height ** 3 / 12.0
        stress = 6.0 * p["load"] * p["length"] / (width * height ** 2)
        deflection = p["load"] * p["length"] ** 3 / (3.0 * p["youngs_modulus"] * inertia)
        mass = width * height * p["length"] * p["density"]
        if stress > p["stress_limit"] or deflection > p["deflection_limit"]:
            continue
        candidate = {{"width_m": width, "height_m": height, "mass_kg": mass, "stress_pa": stress, "deflection_m": deflection}}
        if best is None or mass < best["mass_kg"]:
            best = candidate
if best is None:
    raise RuntimeError("No feasible beam candidate was found")
result = {{
    "design": {{"width_m": best["width_m"], "height_m": best["height_m"]}},
    "metrics": {{"mass_kg": best["mass_kg"], "stress_pa": best["stress_pa"], "deflection_m": best["deflection_m"]}},
    "constraints": [
        {{"name": "stress", "passed": best["stress_pa"] <= p["stress_limit"], "value": best["stress_pa"], "limit": p["stress_limit"]}},
        {{"name": "deflection", "passed": best["deflection_m"] <= p["deflection_limit"], "value": best["deflection_m"], "limit": p["deflection_limit"]}},
    ],
    "equations": [{{"expression": "stress = 6*load*length/(width*height^2)", "symbols": {{"stress": best["stress_pa"], "load": p["load"], "length": p["length"], "width": best["width_m"], "height": best["height_m"]}}}}],
    "units": {{"width": "m", "height": "m", "mass": "kg", "stress": "Pa", "deflection": "m"}},
}}
print(json.dumps(result, sort_keys=True))
"""


def _bridge_script(parameters: Mapping[str, Any]) -> str:
    config = json.dumps(
        {key: value for key, value in parameters.items() if key != "memory_used"},
        sort_keys=True,
    )
    return f"""import json
import math

p = json.loads({config!r})
girder_count = 4
load_per_girder = p["load"] / girder_count
distributed_load = load_per_girder / p["length"]
best = None
for width_cm in range(20, 101, 5):
    for height_cm in range(50, 301, 5):
        width = width_cm / 100.0
        height = height_cm / 100.0
        inertia = width * height ** 3 / 12.0
        moment = load_per_girder * p["length"] / 8.0
        stress = moment * (height / 2.0) / inertia
        deflection = 5.0 * distributed_load * p["length"] ** 4 / (384.0 * p["youngs_modulus"] * inertia)
        mass = girder_count * width * height * p["length"] * p["density"]
        if stress > p["stress_limit"] or deflection > p["deflection_limit"]:
            continue
        candidate = {{"width_m": width, "height_m": height, "girder_count": girder_count, "mass_kg": mass, "stress_pa": stress, "deflection_m": deflection}}
        if best is None or mass < best["mass_kg"]:
            best = candidate
if best is None:
    raise RuntimeError("No feasible bridge screening candidate was found")
result = {{
    "design": {{"width_m": best["width_m"], "height_m": best["height_m"], "girder_count": girder_count}},
    "metrics": {{"mass_kg": best["mass_kg"], "stress_pa": best["stress_pa"], "deflection_m": best["deflection_m"]}},
    "constraints": [
        {{"name": "stress", "passed": best["stress_pa"] <= p["stress_limit"], "value": best["stress_pa"], "limit": p["stress_limit"]}},
        {{"name": "deflection", "passed": best["deflection_m"] <= p["deflection_limit"], "value": best["deflection_m"], "limit": p["deflection_limit"]}},
    ],
    "equations": [{{"expression": "stress = moment*(height/2)/inertia", "symbols": {{"stress": best["stress_pa"], "moment": load_per_girder*p["length"]/8.0, "height": best["height_m"], "inertia": best["width_m"]*best["height_m"]**3/12.0}}}}],
    "units": {{"span": "m", "width": "m", "height": "m", "mass": "kg", "stress": "Pa", "deflection": "m"}},
}}
print(json.dumps(result, sort_keys=True))
"""
