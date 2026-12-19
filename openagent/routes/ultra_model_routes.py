"""Ultra-scale local model engine route contracts and handlers."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote

from ..domain.models.ultra_model_engine import (
    LaunchApprovalRequired,
    UltraModelEngine,
    UltraModelError,
)
from ..adaptive_engine.residency import nvme_storage
from . import (
    JsonRouteResult,
    first_query_value as _first,
    as_int as _as_int,
    parse_bool as _as_bool,
)
from .request_parsing import bad_request, finite_float, forbidden
from ._account_space import body_in_space, in_space, query_in_space
from ._contracts import route_contract


ROUTE_GROUP = "ultra_model"
ROUTES = (
    ("GET", "/api/ultra-model/status"),
    ("GET", "/api/ultra-model/manifests"),
    ("GET", "/api/ultra-model/plans"),
    ("GET", "/api/ultra-model/sessions"),
    ("POST", "/api/ultra-model/manifests"),
    ("POST", "/api/ultra-model/plan"),
    ("POST", "/api/ultra-model/route"),
    ("POST", "/api/ultra-model/calibrate"),
    ("POST", "/api/ultra-model/launch"),
    ("POST", "/api/ultra-model/warmup"),
    ("POST", "/api/ultra-model/verify"),
    ("POST", "/api/ultra-model/sessions/{id}/stop"),
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class UltraModelRouteDependencies:
    engine: UltraModelEngine
    read_json: Any
    # The account whose space this request sees ("" in single-user mode); see ``_account_space``.
    scope_owner: Callable[[], str] = lambda: ""


MAX_LIMIT = 200
MAX_WARMUP_TIMEOUT_SECONDS = 120.0


def _clamped_timeout(value: object) -> float:
    seconds = finite_float(
        value, "timeout"
    )  # a ValueError is answered as a bad request
    return max(1.0, min(seconds, MAX_WARMUP_TIMEOUT_SECONDS))


def _model_file(raw: object, field: str) -> str:
    """A caller-named model file: absolute, existing, and on NVMe storage. Raises ValueError otherwise."""
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{field} is required.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{field} must be an absolute path.")
    if not path.is_file():
        raise ValueError(f"{field} must be an existing file.")
    nvme_storage.require_nvme_path(path)
    return str(path)


def _handle_get(
    path: str, query: str, deps: UltraModelRouteDependencies
) -> JsonRouteResult | None:
    if path not in {
        "/api/ultra-model/status",
        "/api/ultra-model/manifests",
        "/api/ultra-model/plans",
        "/api/ultra-model/sessions",
    }:
        return None
    params = parse_qs(query)
    project = _first(params, "project") or "default"
    limit = max(1, min(_as_int(_first(params, "limit"), 50), MAX_LIMIT))
    if path == "/api/ultra-model/status":
        return JsonRouteResult(deps.engine.status(project=project))
    if path == "/api/ultra-model/manifests":
        return JsonRouteResult(
            {"manifests": deps.engine.manifests(project=project, limit=limit)}
        )
    if path == "/api/ultra-model/plans":
        return JsonRouteResult(
            {"plans": deps.engine.plans(project=project, limit=limit)}
        )
    return JsonRouteResult(
        {"sessions": deps.engine.sessions(project=project, limit=limit)}
    )


_POST_PATHS = frozenset(
    {
        "/api/ultra-model/manifests",
        "/api/ultra-model/plan",
        "/api/ultra-model/route",
        "/api/ultra-model/calibrate",
        "/api/ultra-model/launch",
        "/api/ultra-model/warmup",
        "/api/ultra-model/verify",
    }
)


def _owns_post(path: str) -> bool:
    return path in _POST_PATHS or (
        path.startswith("/api/ultra-model/sessions/") and path.endswith("/stop")
    )


def _unknown_manifest(
    deps: UltraModelRouteDependencies, manifest_id: str, project: str
) -> JsonRouteResult | None:
    """A refusal when *manifest_id* belongs to another account (worded like a missing one)."""
    manifest = (
        deps.engine.get_manifest(manifest_id, project=project) if manifest_id else None
    )
    if manifest is not None and not in_space(manifest["project"], deps.scope_owner()):
        return JsonRouteResult(
            {"error": f"Unknown ultra-model manifest '{manifest_id}'."},
            HTTPStatus.BAD_REQUEST,
        )
    return None


def _unknown_session(
    deps: UltraModelRouteDependencies, session_id: str, project: str
) -> JsonRouteResult | None:
    session = (
        deps.engine.get_session(session_id, project=project) if session_id else None
    )
    if session is not None and not in_space(session["project"], deps.scope_owner()):
        return JsonRouteResult(
            {"error": f"Unknown ultra-model session '{session_id}'."},
            HTTPStatus.BAD_REQUEST,
        )
    return None


def _handle_post(
    path: str, deps: UltraModelRouteDependencies
) -> JsonRouteResult | None:
    payload = deps.read_json()
    project = str(payload.get("project", "default")).strip() or "default"
    try:
        if path == "/api/ultra-model/manifests":
            raw_shards = (
                payload.get("shard_paths")
                if isinstance(payload.get("shard_paths"), list)
                else [payload.get("shard_path", "")]
            )
            shard_paths = [_model_file(item, "shard_paths") for item in raw_shards]
            draft_model_path = str(payload.get("draft_model_path", "")).strip()
            if draft_model_path:
                draft_model_path = _model_file(draft_model_path, "draft_model_path")
            manifest = deps.engine.register_manifest(
                name=str(payload.get("name", "")).strip(),
                shard_paths=shard_paths,
                parameter_count_b=finite_float(
                    payload.get("parameter_count_b", 0), "parameter_count_b"
                ),
                active_parameter_count_b=_optional_float(
                    payload.get("active_parameter_count_b")
                ),
                quantization_bits=finite_float(
                    payload.get("quantization_bits", 4), "quantization_bits"
                ),
                architecture=str(payload.get("architecture", "dense")),
                draft_model_path=draft_model_path,
                project=project,
                metadata=payload.get("metadata")
                if isinstance(payload.get("metadata"), dict)
                else {},
            )
            return JsonRouteResult({"manifest": manifest}, HTTPStatus.CREATED)
        if path in {"/api/ultra-model/plan", "/api/ultra-model/launch"}:
            refusal = _unknown_manifest(
                deps, str(payload.get("manifest_id", "")).strip(), project
            )
            if refusal is not None:
                return refusal
        if path == "/api/ultra-model/plan":
            specification = (
                payload.get("specification")
                if isinstance(payload.get("specification"), dict)
                else {}
            )
            plan = deps.engine.plan(
                manifest_id=str(payload.get("manifest_id", "")).strip(),
                specification=specification,
                project=project,
                context_tokens=_as_int(payload.get("context_tokens"), 4096),
                expected_output_tokens=_as_int(
                    payload.get("expected_output_tokens"), 256
                ),
                hardware=payload.get("hardware")
                if isinstance(payload.get("hardware"), dict)
                else None,
                trusted_nodes=(
                    [
                        item
                        for item in payload["trusted_nodes"]
                        if isinstance(item, dict)
                    ]
                    if isinstance(payload.get("trusted_nodes"), list)
                    else None
                ),
            )
            return JsonRouteResult({"plan": plan}, HTTPStatus.CREATED)
        if path == "/api/ultra-model/route":
            result = deps.engine.route_request(
                str(payload.get("prompt", "")),
                high_assurance=_as_bool(payload.get("high_assurance"), False),
            )
            return JsonRouteResult(result)
        if path == "/api/ultra-model/calibrate":
            calibration = deps.engine.calibrate(
                project=project,
                size_mb=_as_int(payload.get("size_mb"), 32),
            )
            return JsonRouteResult({"calibration": calibration}, HTTPStatus.CREATED)
        if path == "/api/ultra-model/launch":
            result = deps.engine.launch(
                str(payload.get("manifest_id", "")).strip(),
                approved=_as_bool(payload.get("approved"), False),
                project=project,
                executable=str(payload.get("executable", "")).strip() or None,
                host=str(payload.get("host", "127.0.0.1")).strip() or "127.0.0.1",
                port=_as_int(payload.get("port"), 8081),
                allow_distributed=_as_bool(payload.get("allow_distributed"), False),
                keep_warm=_as_bool(payload.get("keep_warm"), True),
            )
            return JsonRouteResult(result, HTTPStatus.ACCEPTED)
        if path == "/api/ultra-model/warmup":
            refusal = _unknown_session(
                deps, str(payload.get("session_id", "")).strip(), project
            )
            if refusal is not None:
                return refusal
            result = deps.engine.warmup(
                str(payload.get("session_id", "")).strip(),
                timeout=_clamped_timeout(payload.get("timeout", 30)),
                project=project,
            )
            return JsonRouteResult(result, HTTPStatus.CREATED)
        if path == "/api/ultra-model/verify":
            raw_evidence = payload.get("evidence", [])
            evidence = raw_evidence if isinstance(raw_evidence, list) else []
            report = deps.engine.verify_output(
                str(payload.get("answer", "")),
                evidence=evidence,
                project=project,
                require_citations=_as_bool(payload.get("require_citations"), True),
                expected_json=_as_bool(payload.get("expected_json"), False),
            )
            return JsonRouteResult({"verification": report}, HTTPStatus.CREATED)
        session_id = unquote(
            path.removeprefix("/api/ultra-model/sessions/").removesuffix("/stop")
        ).strip("/")
        refusal = _unknown_session(deps, session_id, project)
        if refusal is not None:
            return refusal
        stopped = deps.engine.stop(
            session_id,
            reason=str(payload.get("reason", "user requested stop")),
            project=project,
        )
        return JsonRouteResult({"session": stopped})
    except LaunchApprovalRequired as exc:
        return forbidden(exc)
    except (UltraModelError, ValueError, TypeError) as exc:
        return bad_request(exc)


handle_get = query_in_space(_handle_get)
handle_post = body_in_space(_handle_post, _owns_post)


def _optional_float(value: object) -> float | None:
    if value in {None, ""}:
        return None
    return finite_float(value, "active_parameter_count_b")
