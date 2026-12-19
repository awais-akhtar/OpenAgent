"""Execution engine shared by local tools and optional adapters."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import copy
from dataclasses import replace
import json
import time
from typing import Any, Callable

from openagent.infrastructure.persistence.owner_space import carry_account
from ...infrastructure.persistence.models import AuditEvent, utc_timestamp as _now
from .context import ExecutionContext, ToolCancelled, TraceContext
from .policy import PermissionPolicy
from .registry import ToolRegistry
from .schema import ToolRequest, ToolResult


class ToolRuntime:
    """Run registered tools with one policy and one result envelope."""

    def __init__(
        self,
        store: Any = None,
        *,
        max_output_bytes: int = 100_000,
        consume_approval: Callable[..., bool] | None = None,
    ) -> None:
        self.store = store
        # Spends a human approval bound to one tool call. Without it no id is accepted.
        self.consume_approval = consume_approval
        self.max_output_bytes = max(1_000, int(max_output_bytes))
        self.registry = ToolRegistry()
        self.policy = PermissionPolicy()

    def describe(self) -> dict[str, Any]:
        return {
            "tools": [spec.to_dict() for spec in self.registry.list()],
            "policy": {
                "local_first": True,
                "external_network": "approval_id required",
                "approval": "single use; action tool.execute with payload {tool, arguments}, resolved by the owner",
                "result_limit_bytes": self.max_output_bytes,
            },
        }

    def execute(self, request: ToolRequest) -> ToolResult:
        # ToolRequest is frozen, but its nested arguments are not. Snapshot once
        # so validation, approval consumption, and execution observe one payload.
        try:
            request = replace(request, arguments=copy.deepcopy(request.arguments))
        except Exception:
            started_at = _now()
            started = time.monotonic()
            result = self._finish(
                request,
                started_at,
                started,
                False,
                "failed",
                error="tool arguments could not be snapshotted",
            )
            self._audit(request, result)
            return result
        started_at = _now()
        started = time.monotonic()
        context: ExecutionContext | None = None
        future: Any = None
        try:
            registration = self.registry.get(request.tool)
        except KeyError as exc:
            result = self._finish(
                request, started_at, started, False, "failed", error=str(exc)
            )
            self._audit(request, result)
            return result
        # Reject malformed requests and operations outside the runtime boundary
        # before spending a single-use approval.
        try:
            self._validate_arguments(registration.spec.input_schema, request.arguments)
        except (TypeError, ValueError) as exc:
            result = self._finish(
                request, started_at, started, False, "failed", error=str(exc)
            )
            self._audit(request, result)
            return result
        if registration.spec.risk >= 3:
            decision = self.policy.decide(registration.spec, request)
            result = self._finish(
                request,
                started_at,
                started,
                False,
                decision.status,
                error=decision.reason,
            )
            self._audit(request, result)
            return result
        try:
            if request.approval_id and not (
                self.consume_approval
                and self.consume_approval(
                    request.approval_id,
                    tool=request.tool,
                    arguments=request.arguments,
                    project=request.project,
                    owner=request.owner,
                )
            ):
                request = replace(
                    request, approval_id=""
                )  # an id nobody approved is no approval
        except Exception as exc:
            result = self._finish(
                request, started_at, started, False, "failed", error=str(exc)
            )
            self._audit(request, result)
            return result
        decision = self.policy.decide(registration.spec, request)
        if not decision.allowed:
            result = self._finish(
                request,
                started_at,
                started,
                False,
                decision.status,
                error=decision.reason,
            )
            self._audit(request, result)
            return result
        try:
            context = ExecutionContext(
                request, TraceContext(request.trace_id, request.span_id)
            )
            pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="openagent-tool"
            )
            future = pool.submit(
                carry_account(registration.handler), request.arguments, context
            )
            try:
                output = future.result(timeout=max(0.1, float(request.timeout_seconds)))
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            result = self._finish(
                request,
                started_at,
                started,
                True,
                "succeeded",
                output=self._bound(output),
            )
        except FutureTimeout:
            if context is not None:
                context.cancel()
            if future is not None:
                future.cancel()
            result = self._finish(
                request,
                started_at,
                started,
                False,
                "timeout",
                error="tool execution exceeded its timeout",
            )
        except ToolCancelled as exc:
            result = self._finish(
                request, started_at, started, False, "cancelled", error=str(exc)
            )
        except Exception as exc:
            result = self._finish(
                request, started_at, started, False, "failed", error=str(exc)
            )
        self._audit(request, result)
        return result

    def execute_named(
        self,
        tool: str,
        arguments: dict[str, Any] | None = None,
        *,
        project: str = "default",
        owner: str = "local",
        approval_id: str = "",
        timeout_seconds: float = 30.0,
        network: str = "none",
    ) -> ToolResult:
        return self.execute(
            ToolRequest(
                tool=tool,
                arguments=arguments or {},
                project=project,
                owner=owner,
                approval_id=approval_id,
                timeout_seconds=timeout_seconds,
                network=network,
            )
        )

    @staticmethod
    def _validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be an object")
        required = schema.get("required", []) if isinstance(schema, dict) else []
        missing = [str(name) for name in required if str(name) not in arguments]
        if missing:
            raise ValueError(f"missing required arguments: {', '.join(missing)}")

    def _bound(self, value: Any) -> Any:
        try:
            encoded = json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            encoded = json.dumps(str(value))
        if len(encoded.encode("utf-8")) <= self.max_output_bytes:
            return value
        return {
            "truncated": True,
            "preview": encoded.encode("utf-8")[: self.max_output_bytes // 2].decode(
                "utf-8", errors="ignore"
            ),
            "limit_bytes": self.max_output_bytes,
        }

    def _finish(
        self,
        request: ToolRequest,
        started_at: str,
        started: float,
        success: bool,
        status: str,
        *,
        output: Any = None,
        error: str = "",
    ) -> ToolResult:
        return ToolResult(
            success=success,
            status=status,
            tool=request.tool,
            output=output,
            error=error,
            trace_id=request.trace_id,
            span_id=request.span_id,
            started_at=started_at,
            completed_at=_now(),
            duration_ms=(time.monotonic() - started) * 1000,
        )

    def _audit(self, request: ToolRequest, result: ToolResult) -> None:
        if self.store is None:
            return
        self.store.add_audit_event(
            AuditEvent(
                actor="tool-runtime",
                action="tool.execute",
                resource=f"tool:{request.tool}",
                project=request.project,
                status="allowed" if result.success else result.status,
                metadata={
                    "owner": request.owner,
                    "trace_id": result.trace_id,
                    "span_id": result.span_id,
                    "status": result.status,
                    "duration_ms": result.duration_ms,
                },
            )
        )
