"""Scientific AI route contracts and local workflow handlers."""

from __future__ import annotations

from dataclasses import dataclass, replace
import base64
import hashlib
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

from ..science.agent import ScientificAgent
from ..science.computing.neural_operator import DeepONet, FNO, PINN
from ..science.experiment import ExperimentPlanner
from ..science.execution import ScientificCodeRunner
from ..science.multimodal.fusion import MultimodalScientificContext
from ..science.materials.catalog import list_public_materials_datasets
from ..science import simulated_lab
from ..science.service import ScientificService
from ..science.tools import (
    COMSOLTool,
    FenicsTool,
    LAMMPSTool,
    OpenFOAMTool,
    discover_scientific_tools,
)
from . import JsonRouteResult
from .request_parsing import bad_request, forbidden, not_found
from ._account_space import account_space, public_payload
from ._contracts import route_contract


ROUTE_GROUP = "science"
ROUTES = (
    ("GET", "/api/science/status"),
    ("GET", "/api/science/tools"),
    ("GET", "/api/science/memory"),
    ("GET", "/api/science/experiments"),
    ("GET", "/api/science/executions"),
    ("GET", "/api/science/simulations"),
    ("GET", "/api/science/simulations/job"),
    ("GET", "/api/science/materials/datasets"),
    ("GET", "/api/science/materials/catalog"),
    ("POST", "/api/science/run"),
    ("POST", "/api/science/multimodal"),
    ("POST", "/api/science/experiments"),
    ("POST", "/api/science/execute"),
    ("POST", "/api/science/simulations"),
    ("POST", "/api/science/simulations/queue"),
    ("POST", "/api/science/simulations/cancel"),
    ("POST", "/api/science/memory"),
    ("POST", "/api/science/materials/datasets"),
    ("POST", "/api/science/materials/analyse"),
    ("POST", "/api/science/materials/catalog/import"),
    ("POST", "/api/science/materials/catalog/analyse"),
    ("POST", "/api/science/operators/deeponet"),
    ("POST", "/api/science/engineering/optimize"),
    ("POST", "/api/science/verify"),
    ("POST", "/api/science/simulate"),
    ("GET", "/api/science/lab"),
    ("GET", "/api/science/experiments/runs"),
    ("GET", "/api/science/experiments/runs/job"),
    ("POST", "/api/science/experiments/run"),
    ("POST", "/api/science/experiments/runs/cancel"),
)
EXPERIMENT_JOB = "science.experiment"
SIMULATION_JOB = "science.simulate"


def _owned_job(
    deps: ScienceRouteDependencies, job_id: str, project: str, job_type: str
) -> dict[str, Any] | None:
    """The job when it is of *job_type*, in *project* and queued by the caller; otherwise None."""
    job = deps.service.store.get_job(job_id) if deps.service is not None else None
    if not job or job.get("job_type") != job_type or job.get("project") != project:
        return None
    return (
        job
        if (job.get("payload") or {}).get("owner") == deps.auth_scope_owner()
        else None
    )


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class ScienceRouteDependencies:
    agent: ScientificAgent
    run_agent: Any
    read_json: Any
    service: ScientificService | None = None
    gateway: Any = None
    auth_scope_owner: Any = lambda: ""
    # The account whose space this request sees ("" in single-user mode); see ``_account_space``.
    scope_owner: Any = lambda: ""


# These keep the plain project: their rows or jobs already carry the owner themselves.
_OWNER_KEYED = frozenset(
    {
        "/api/science/simulations",
        "/api/science/simulations/job",
        "/api/science/simulations/queue",
        "/api/science/simulations/cancel",
        "/api/science/experiments/runs",
        "/api/science/experiments/runs/job",
        "/api/science/experiments/run",
        "/api/science/experiments/runs/cancel",
    }
)


def _in_space(
    handle: Any, project: str, path: str, deps: ScienceRouteDependencies
) -> Any:
    """Run *handle* with the caller's account space as the project, reporting the public name."""
    space = (
        project if path in _OWNER_KEYED else account_space(project, deps.scope_owner())
    )
    result = handle(space)
    if space != project and isinstance(result, JsonRouteResult):
        return replace(result, payload=public_payload(result.payload, space, project))
    return result


def handle_get(
    path: str, query: str, deps: ScienceRouteDependencies
) -> JsonRouteResult | None:
    params = parse_qs(query)
    project = str(params.get("project", ["default"])[0]).strip() or "default"
    return _in_space(
        lambda space: _handle_get(path, params, space, deps), project, path, deps
    )


def _handle_get(
    path: str,
    params: dict[str, list[str]],
    project: str,
    deps: ScienceRouteDependencies,
) -> JsonRouteResult | None:
    if path == "/api/science/tools":
        return JsonRouteResult(
            {
                "tools": [item.to_dict() for item in discover_scientific_tools()],
                "operator_learning": [FNO().family, DeepONet().family, PINN().family],
                "privacy_boundary": "Only local package discovery is performed.",
            }
        )
    if path == "/api/science/memory":
        if deps.service is None:
            return JsonRouteResult(
                {"error": "Scientific persistence is unavailable."},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        return JsonRouteResult({"memory": deps.service.list_memory(project=project)})
    if path == "/api/science/experiments":
        if deps.service is None:
            return JsonRouteResult(
                {"error": "Scientific persistence is unavailable."},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        return JsonRouteResult(
            {"experiments": deps.service.list_experiment_proposals(project=project)}
        )
    if path == "/api/science/executions":
        if deps.service is None:
            return JsonRouteResult(
                {"error": "Scientific persistence is unavailable."},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        return JsonRouteResult(
            {"executions": deps.service.list_execution_results(project=project)}
        )
    if path == "/api/science/simulations":
        if deps.service is None:
            return JsonRouteResult(
                {"error": "Scientific persistence is unavailable."},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        return JsonRouteResult(
            {
                "simulations": deps.service.list_simulations(
                    project=project, owner=deps.auth_scope_owner()
                )
            }
        )
    if path in {"/api/science/simulations/job", "/api/science/experiments/runs/job"}:
        if deps.service is None:
            return JsonRouteResult(
                {"error": "Scientific persistence is unavailable."},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        job_id = str(params.get("id", [""])[0]).strip()
        if not job_id:
            return JsonRouteResult({"error": "id is required."}, HTTPStatus.BAD_REQUEST)
        job_type = (
            SIMULATION_JOB if path == "/api/science/simulations/job" else EXPERIMENT_JOB
        )
        job = _owned_job(deps, job_id, project, job_type)
        if job is None:
            return JsonRouteResult({"error": "Job not found."}, HTTPStatus.NOT_FOUND)
        return JsonRouteResult({"job": job})
    if path == "/api/science/lab":
        return JsonRouteResult(
            {
                "simulated": True,
                "instrument": simulated_lab.INSTRUMENT,
                "model": simulated_lab.MODEL,
                "limits": simulated_lab.envelope(),
                "max_conditions": simulated_lab.MAX_CONDITIONS,
                "detector_limit": simulated_lab.DETECTOR_LIMIT,
            }
        )
    if path == "/api/science/experiments/runs":
        if deps.service is None:
            return JsonRouteResult(
                {"error": "Scientific persistence is unavailable."},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        return JsonRouteResult(
            {
                "runs": deps.service.list_simulated_experiments(
                    project=project, owner=deps.auth_scope_owner()
                )
            }
        )
    if path == "/api/science/materials/datasets":
        if deps.service is None:
            return JsonRouteResult(
                {"error": "Scientific persistence is unavailable."},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        return JsonRouteResult(
            {"datasets": deps.service.list_material_datasets(project=project)}
        )
    if path == "/api/science/materials/catalog":
        return JsonRouteResult(
            {
                "datasets": list_public_materials_datasets(),
                "privacy_boundary": "Listing the bundled metadata is local. Importing records requires separate network and license approval.",
            }
        )
    if path != "/api/science/status":
        return None
    return JsonRouteResult(
        {
            "status": "ready",
            "workflows": [
                {"id": "scientific_review", "label": "Scientific review"},
                {
                    "id": "heat_equation",
                    "label": "Heat equation and operator surrogate",
                },
                {"id": "beam_optimization", "label": "Engineering beam optimisation"},
                {
                    "id": "heat_exchanger_optimization",
                    "label": "Profiled heat-exchanger optimisation",
                },
                {"id": "materials_discovery", "label": "Materials property discovery"},
                {"id": "multimodal_fusion", "label": "Multimodal scientific evidence"},
            ],
            "backends": {
                "numpy": _optional_module("numpy"),
                "scipy": _optional_module("scipy"),
                "torch": _optional_module("torch"),
            },
            "capabilities": [
                "scientific_memory",
                "experiment_planning",
                "bounded_execution",
                "profiling",
                "deeponet_training",
                "materials_reporting",
                "multimodal_observations",
                "optimizer_selection",
                "approved_citation_resolution",
            ],
            "optimizer_methods": ["random", "differential_evolution", "minimize"],
            "privacy_boundary": "Scientific calculations and evidence stay local unless a verification request explicitly approves external citation resolution.",
        }
    )


def handle_post(path: str, deps: ScienceRouteDependencies) -> JsonRouteResult | None:
    if path not in {item[1] for item in ROUTES if item[0] == "POST"}:
        return None
    payload = deps.read_json()
    project = str(payload.get("project", "default")).strip() or "default"
    return _in_space(
        lambda space: _handle_post(path, payload, space, deps), project, path, deps
    )


def _handle_post(
    path: str, payload: dict[str, Any], project: str, deps: ScienceRouteDependencies
) -> JsonRouteResult | None:
    try:
        if path == "/api/science/simulations/queue":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific persistence is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            from openagent.application.worker import WorkerRuntime

            parameters = payload.get("parameters", {})
            if not isinstance(parameters, dict):
                raise ValueError("parameters must be an object")
            job = WorkerRuntime(deps.service.store).enqueue(
                SIMULATION_JOB,
                {
                    "parameters": parameters,
                    "instrument": str(payload.get("instrument", "spectrograph")),
                    "owner": deps.auth_scope_owner(),
                },
                project=project,
            )
            return JsonRouteResult({"job": job}, HTTPStatus.ACCEPTED)
        if path == "/api/science/experiments/run":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific persistence is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            from openagent.application.worker import WorkerRuntime

            fixed = payload.get("fixed", {})
            if not isinstance(fixed, dict):
                raise ValueError("fixed must be an object")
            proposal = None
            if payload.get("proposal_id"):
                try:
                    conditions, proposal = deps.service.proposal_conditions(
                        project=account_space(project, deps.scope_owner()),
                        proposal_id=str(payload["proposal_id"]),
                    )
                except LookupError as exc:
                    return not_found(exc)
            else:
                conditions = payload.get("conditions", [])
                if not isinstance(conditions, list):
                    raise ValueError("conditions must be a list of objects")
            # Checked before queueing: an unsafe plan is refused, never started.
            simulated_lab.validate_plan(conditions, fixed)
            job = WorkerRuntime(deps.service.store).enqueue(
                EXPERIMENT_JOB,
                {
                    "owner": deps.auth_scope_owner(),
                    "conditions": conditions,
                    "fixed": fixed,
                    "proposal": proposal,
                },
                project=project,
                max_attempts=2,
            )
            return JsonRouteResult({"job": job}, HTTPStatus.ACCEPTED)
        if path in {
            "/api/science/simulations/cancel",
            "/api/science/experiments/runs/cancel",
        }:
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific persistence is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            job_type = (
                SIMULATION_JOB
                if path == "/api/science/simulations/cancel"
                else EXPERIMENT_JOB
            )
            job_id = str(payload.get("job_id", ""))
            if _owned_job(deps, job_id, project, job_type) is None:
                return JsonRouteResult(
                    {"error": "Simulation job not found."}, HTTPStatus.NOT_FOUND
                )
            return JsonRouteResult({"job": deps.service.store.cancel_job(job_id)})
        if path == "/api/science/simulations":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific persistence is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            parameters = payload.get("parameters", {})
            if not isinstance(parameters, dict):
                raise ValueError("parameters must be an object")
            return JsonRouteResult(
                {
                    "simulation": deps.service.simulate_spectrum(
                        project=project,
                        parameters=parameters,
                        owner=deps.auth_scope_owner(),
                        instrument=str(payload.get("instrument", "spectrograph")),
                    )
                },
                HTTPStatus.CREATED,
            )
        if path == "/api/science/run":
            goal = str(payload.get("goal", "")).strip()
            run = deps.run_agent(goal, project=project)
            serialized = (
                deps.service.serialize_agent_run(run)
                if deps.service is not None and isinstance(run, dict)
                else {"run": run}
            )
            return JsonRouteResult(serialized, HTTPStatus.CREATED)
        if path == "/api/science/experiments":
            candidates = payload.get("candidates", [])
            if not isinstance(candidates, list) or not all(
                isinstance(item, dict) for item in candidates
            ):
                raise ValueError("candidates must be a list of objects")
            proposals = ExperimentPlanner().propose(
                str(payload.get("goal", "")), candidates
            )
            serialized = [item.to_dict() for item in proposals]
            history = (
                deps.service.save_experiment_proposal(
                    project=project,
                    goal=str(payload.get("goal", "")),
                    candidates=candidates,
                    proposals=serialized,
                )
                if deps.service is not None
                else None
            )
            response = {"experiments": serialized}
            if history is not None:
                response["history"] = history
            return JsonRouteResult(response, HTTPStatus.CREATED)
        if path == "/api/science/execute":
            if payload.get("approved") is not True:
                return JsonRouteResult(
                    {"error": "Scientific code execution requires explicit approval."},
                    HTTPStatus.FORBIDDEN,
                )
            code = str(payload.get("code", ""))
            if not code.strip():
                raise ValueError("code is required")
            record = ScientificCodeRunner().run(
                code,
                timeout_seconds=min(
                    30.0, max(0.1, float(payload.get("timeout_seconds", 10.0)))
                ),
                memory_limit_mb=min(
                    16_384, max(32, int(payload.get("memory_limit_mb", 512)))
                ),
                retries=min(3, max(0, int(payload.get("retries", 0)))),
            )
            result = record.to_dict()
            if deps.service is not None:
                result = deps.service.save_execution_result(
                    project=project,
                    result=result,
                    code_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest(),
                )
            return JsonRouteResult({"execution": result}, HTTPStatus.CREATED)
        if path == "/api/science/memory":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific persistence is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            event = deps.service.remember(
                project=project,
                category=str(payload.get("category", "assumption")),
                name=str(payload.get("name", "")),
                value=payload.get("value"),
                unit=str(payload.get("unit", "")),
                source=str(payload.get("source", "user")),
            )
            return JsonRouteResult({"memory": event}, HTTPStatus.CREATED)
        if path == "/api/science/materials/datasets":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific persistence is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            records = payload.get("records", [])
            if not isinstance(records, list) or not all(
                isinstance(item, dict) for item in records
            ):
                raise ValueError("records must be a list of objects")
            saved = deps.service.save_material_dataset(
                project=project,
                name=str(payload.get("name", "Materials dataset")),
                target=str(payload.get("target", "")),
                records=records,
                source=str(payload.get("source", "upload")),
            )
            return JsonRouteResult(saved, HTTPStatus.CREATED)
        if path == "/api/science/materials/analyse":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific persistence is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            records = payload.get("records", [])
            candidates = payload.get("candidates", [])
            if not isinstance(records, list) or not all(
                isinstance(item, dict) for item in records
            ):
                raise ValueError("records must be a list of objects")
            if not isinstance(candidates, list) or not all(
                isinstance(item, dict) for item in candidates
            ):
                raise ValueError("candidates must be a list of objects")
            result = deps.service.analyse_materials(
                project=project,
                records=records,
                target=str(payload.get("target", "")),
                candidates=candidates,
                maximize=bool(payload.get("maximize", True)),
            )
            return JsonRouteResult({"analysis": result}, HTTPStatus.CREATED)
        if path == "/api/science/materials/catalog/import":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific persistence is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            result = deps.service.import_public_material_dataset(
                project=project,
                dataset_id=str(payload.get("dataset_id", "")),
                allow_external=payload.get("allow_external") is True,
                license_accepted=payload.get("license_accepted") is True,
            )
            return JsonRouteResult({"import": result}, HTTPStatus.CREATED)
        if path == "/api/science/materials/catalog/analyse":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific persistence is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            result = deps.service.analyse_public_material_dataset(
                project=project,
                dataset_id=str(payload.get("dataset_id", "")),
                allow_external=payload.get("allow_external") is True,
                license_accepted=payload.get("license_accepted") is True,
                seed=int(payload.get("seed", 31)),
            )
            return JsonRouteResult({"analysis": result}, HTTPStatus.CREATED)
        if path == "/api/science/operators/deeponet":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific operator training is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            inputs = _numeric_matrix(payload.get("inputs"), "inputs")
            outputs = _numeric_matrix(payload.get("outputs"), "outputs")
            evaluation_inputs = _numeric_matrix(
                payload.get("evaluation_inputs", []),
                "evaluation_inputs",
                allow_empty=True,
            )
            evaluation_outputs = _numeric_matrix(
                payload.get("evaluation_outputs", []),
                "evaluation_outputs",
                allow_empty=True,
            )
            result = deps.service.train_deeponet(
                project=project,
                inputs=inputs,
                outputs=outputs,
                evaluation_inputs=evaluation_inputs,
                evaluation_outputs=evaluation_outputs,
                backend=str(payload.get("backend", "auto")),
                hidden=min(512, max(2, int(payload.get("hidden", 48)))),
                basis=min(512, max(2, int(payload.get("basis", 24)))),
                epochs=min(20_000, max(1, int(payload.get("epochs", 350)))),
                seed=int(payload.get("seed", 7)),
            )
            return JsonRouteResult({"operator": result}, HTTPStatus.CREATED)
        if path == "/api/science/engineering/optimize":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific optimisation is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            result = deps.service.optimize_engineering(
                project=project,
                method=str(payload.get("method", "random")),
                iterations=min(50_000, max(1, int(payload.get("iterations", 800)))),
                stress_limit=float(payload.get("stress_limit", 250e6)),
                deflection_limit=float(payload.get("deflection_limit", 0.005)),
                benchmark=bool(payload.get("benchmark", False)),
            )
            return JsonRouteResult({"optimization": result}, HTTPStatus.CREATED)
        if path == "/api/science/verify":
            if deps.service is None:
                return JsonRouteResult(
                    {"error": "Scientific verification is unavailable."},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            if "external_citation_lookup_approved" in payload and not isinstance(
                payload.get("external_citation_lookup_approved"), bool
            ):
                raise ValueError("external_citation_lookup_approved must be a boolean")
            return JsonRouteResult(
                {"verification": deps.service.verify(project=project, payload=payload)},
                HTTPStatus.CREATED,
            )
        if path == "/api/science/simulate":
            if payload.get("approved") is not True:
                return JsonRouteResult(
                    {
                        "error": "Running a configured local simulator requires explicit approval."
                    },
                    HTTPStatus.FORBIDDEN,
                )
            simulator_id = str(payload.get("simulator", "fenics")).lower()
            adapters = {
                "fenics": FenicsTool(),
                "openfoam": OpenFOAMTool(),
                "comsol": COMSOLTool(),
                "lammps": LAMMPSTool(),
            }
            adapter = adapters.get(simulator_id)
            if adapter is None:
                raise ValueError(
                    "simulator must be fenics, openfoam, comsol, or lammps"
                )
            inputs = payload.get("inputs", {})
            if not isinstance(inputs, dict):
                raise ValueError("inputs must be an object")
            capability = adapter.capability()
            if not capability.available:
                return JsonRouteResult(
                    {
                        "error": f"The configured {simulator_id} simulator is unavailable on this installation.",
                        "capability": capability.to_dict(),
                    },
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            result = adapter.run(inputs=inputs)
            return JsonRouteResult(
                {"simulation": result, "capability": capability.to_dict()},
                HTTPStatus.CREATED,
            )
        context = MultimodalScientificContext()
        for item in (
            payload.get("documents", [])
            if isinstance(payload.get("documents"), list)
            else []
        ):
            if isinstance(item, dict):
                encoded = str(item.get("base64", ""))
                if encoded:
                    context.add_document(
                        str(item.get("name", "document")),
                        base64.b64decode(encoded, validate=True),
                        media_type=str(item.get("media_type", "")),
                    )
        for item in (
            payload.get("text", []) if isinstance(payload.get("text"), list) else []
        ):
            if isinstance(item, dict):
                context.add_text(
                    str(item.get("name", "text")), str(item.get("content", ""))
                )
        for item in (
            payload.get("sensor_csv", [])
            if isinstance(payload.get("sensor_csv"), list)
            else []
        ):
            if isinstance(item, dict):
                context.add_sensor_csv(
                    str(item.get("name", "sensor.csv")), str(item.get("content", ""))
                )
        for item in (
            payload.get("images", []) if isinstance(payload.get("images"), list) else []
        ):
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("values"), list):
                context.add_image(
                    str(item.get("name", "image")),
                    [float(value) for value in item["values"]],
                    width=int(item.get("width", 0) or 0),
                    height=int(item.get("height", 0) or 0),
                )
            elif str(item.get("base64", "")):
                context.add_image_bytes(
                    str(item.get("name", "image")),
                    base64.b64decode(str(item["base64"]), validate=True),
                    media_type=str(item.get("media_type", "image/png")),
                    gateway=deps.gateway,
                    vlm_model=str(item.get("vlm_model", payload.get("vlm_model", ""))),
                    provider_id=str(
                        item.get("provider_id", payload.get("provider_id", "auto"))
                    ),
                    allow_external=item.get(
                        "allow_external", payload.get("allow_external", False)
                    )
                    is True,
                )
        for item in (
            payload.get("simulations", [])
            if isinstance(payload.get("simulations"), list)
            else []
        ):
            if isinstance(item, dict):
                context.add_simulation(
                    str(item.get("name", "simulation.json")), item.get("content", {})
                )
        response = deps.agent.run_multimodal(
            str(payload.get("goal", "Explain the supplied evidence")),
            context,
            project=project,
        )
        summary = context.summary()
        observations = [
            {
                "name": item.get("name", ""),
                "kind": item.get("kind", ""),
                "observations": item.get("vlm", {}).get("observations", []),
            }
            for item in summary["items"]
            if isinstance(item, dict) and isinstance(item.get("vlm"), dict)
        ]
        return JsonRouteResult(
            {
                "run": response.to_record(),
                "context": summary,
                "observations": observations,
            },
            HTTPStatus.CREATED,
        )
    except PermissionError as exc:
        return forbidden(exc)
    except (KeyError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
        # OverflowError: int(float("inf")) and float(10**400) from request numbers are bad input, not a server fault.
        return bad_request(exc)


def _optional_module(name: str) -> bool:
    try:
        __import__(name)
    except Exception:
        return False
    return True


def _numeric_matrix(
    value: Any, field: str, *, allow_empty: bool = False
) -> list[list[float]]:
    if allow_empty and value == []:
        return []
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(row, list) and row for row in value)
    ):
        raise ValueError(f"{field} must be a non-empty matrix")
    try:
        return [[float(item) for item in row] for row in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must contain only numeric values") from exc
