"""Durable local background worker for OpenAgent jobs."""

from __future__ import annotations

import argparse
import logging
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openagent.domain.calendar.calendar_sync import CalendarSyncManager
from openagent.domain.calendar.calendar_system import CalendarSystem
from openagent.domain.communications.communication import CommunicationHub
from openagent.application.production_runtime import space_owner
from openagent.config import cli_entry, default_home
from openagent.infrastructure.persistence.owner_space import (
    ACCOUNT_SPACE_SEPARATOR,
    acting_account,
    current_account,
)
from openagent.infrastructure.util.backoff import ExponentialBackoff
from openagent.infrastructure.util.text import stored_error_text
from openagent.domain.training.fine_tuning import FineTuningManager
from openagent.domain.models.local_ai import LocalAIInfrastructure
from openagent.model_gateway import ModelGateway
from openagent.infrastructure.persistence.models import (
    AuditEvent,
    ContextEvent,
    utc_now,
)
from openagent.domain.research.research import ResearchEngine
from openagent.domain.research.research_lifecycle import ResearchLifecycle
from openagent.domain.research.scraper import WebScraper
from openagent.domain.automation.scheduler import Scheduler
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.domain.automation.workflows import WorkflowEngine


JobHandler = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
LOG = logging.getLogger(__name__)


# Payload key naming the account that queued a job (set only where accounts are separate).
_REQUESTER = "_requested_by"


class WorkerRuntime:
    """Lease and execute durable local queue jobs."""

    def __init__(
        self,
        store: OpenAgentStore,
        *,
        worker_id: str | None = None,
        gateway: ModelGateway | None = None,
    ) -> None:
        self.store = store
        self._owns_gateway = gateway is None
        self.gateway = gateway or ModelGateway()
        self._stop = threading.Event()
        self.worker_id = worker_id or f"{socket.gethostname()}:{time.time_ns()}"
        self.handlers: dict[str, JobHandler] = {
            "echo": self._echo,
            "workflow.run": self._workflow_run,
            "communication.sync": self._communication_sync,
            "calendar.sync": self._calendar_sync,
            "model.download": self._model_download,
            "model.setup": self._model_setup,
            "model.quantize": self._model_quantize,
            "knowledge.ingest": self._knowledge_ingest,
            "scraper.run": self._scraper_run,
            "research.run": self._research_run,
            "tasks.run_due": self._tasks_run_due,
            "finetune.progress": self._finetune_progress,
            "science.simulate": self._science_simulate,
            "science.experiment": self._science_experiment,
        }

    def enqueue(
        self,
        job_type: str,
        payload: dict[str, Any] | None = None,
        *,
        project: str = "default",
        priority: int = 0,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        # The job runs later, possibly elsewhere: keep who asked for it. Never the caller's value.
        payload = {
            key: value for key, value in (payload or {}).items() if key != _REQUESTER
        }
        if current_account():
            payload[_REQUESTER] = current_account()
        job = self.store.enqueue_job(
            job_type,
            payload,
            project=project,
            priority=priority,
            max_attempts=max_attempts,
        )
        audit_error = self._audit_job(
            action="worker.job.queued",
            job_id=str(job["id"]),
            project=project,
            metadata={"job_type": job_type, "priority": priority},
        )
        if audit_error:
            job["audit_error"] = audit_error
        return job

    def _audit_job(
        self,
        *,
        action: str,
        job_id: str,
        project: str,
        metadata: dict[str, Any],
        status: str = "allowed",
    ) -> str:
        """Report an audit failure without changing an already committed queue state."""
        try:
            self.store.add_audit_event(
                AuditEvent(
                    actor="worker",
                    action=action,
                    resource=f"job:{job_id}",
                    project=project,
                    status=status,
                    metadata=metadata,
                )
            )
        except Exception as exc:  # noqa: BLE001 - queue settlement has already committed
            return f"Audit event could not be recorded ({type(exc).__name__})."
        return ""

    def run_once(
        self,
        *,
        lease_seconds: int = 300,
        retry_delay_seconds: int = 30,
        job_type: str = "",
    ) -> dict[str, Any]:
        job = self.store.lease_job(
            self.worker_id, lease_seconds=lease_seconds, job_type=job_type
        )
        if job is None:
            return {
                "status": "idle",
                "worker_id": self.worker_id,
                "message": "No ready job in the local queue.",
            }
        # Recorded for the job's own account, not for whoever happened to trigger this run.
        payload = job["payload"] if isinstance(job.get("payload"), dict) else {}
        project = str(job.get("project", "default"))
        space = space_owner(project) if ACCOUNT_SPACE_SEPARATOR in project else ""
        # Account-space projects carry their authoritative owner. Do not let
        # persisted job payload metadata select another account at execution.
        with acting_account(space or str(payload.get(_REQUESTER, ""))):
            return self._run_leased(job, payload, lease_seconds, retry_delay_seconds)

    def _run_leased(
        self,
        job: dict[str, Any],
        payload: dict[str, Any],
        lease_seconds: int,
        retry_delay_seconds: int,
    ) -> dict[str, Any]:
        job_id = str(job["id"])
        job_type = str(job["job_type"])
        try:
            progress = self.store.update_job_progress(
                job_id,
                progress=20,
                message=f"Running {job_type}.",
                worker_id=self.worker_id,
            )
            lease = progress.get("lease") if progress else None
            if (
                not progress
                or progress.get("state") != "running"
                or not isinstance(lease, dict)
                or lease.get("worker_id") != self.worker_id
                or str(lease.get("lease_until", "")) <= utc_now()
            ):
                return {"status": "lease_lost", "job": progress}
            handler = self.handlers.get(job_type)
            if handler is None:
                raise ValueError(
                    f"No worker handler is registered for job type '{job_type}'."
                )
            result = self._run_with_heartbeat(
                handler, payload, job, job_id, lease_seconds
            )
            handler_audit_error = (
                str(result.get("audit_error", ""))
                if job_type in {"science.simulate", "science.experiment"}
                else ""
            )
            worker_committed = (
                job_type == "science.simulate"
                and result.pop("_worker_committed", False) is True
            )
            if worker_committed:
                completed = self.store.get_job(job_id)
                settled = bool(completed and completed.get("state") == "completed")
            else:
                completed = self.store.complete_job(
                    job_id, result, worker_id=self.worker_id
                )
                settled = (
                    bool(completed.pop("_worker_settled", False))
                    if completed
                    else False
                )
            if not settled or completed.get("state") != "completed":
                status = (
                    "cancelled"
                    if completed and completed.get("state") == "cancelled"
                    else "lease_lost"
                )
                return {"status": status, "job": completed}
        except Exception as exc:  # noqa: BLE001 - worker must capture all job failures
            error = stored_error_text(exc, "Worker job failed.")
            failed = self.store.fail_job(
                job_id,
                error,
                retry_delay_seconds=retry_delay_seconds,
                worker_id=self.worker_id,
            )
            settled = bool(failed.pop("_worker_settled", False)) if failed else False
            if not settled:
                status = (
                    "cancelled"
                    if failed and failed.get("state") == "cancelled"
                    else "lease_lost"
                )
                return {"status": status, "job": failed, "error": error}
            audit_error = self._audit_job(
                action="worker.job.failed",
                job_id=job_id,
                project=str(job.get("project", "default")),
                status="failed",
                metadata={"job_type": job_type, "error": error},
            )
            response = {"status": "failed", "job": failed, "error": error}
            if audit_error:
                response["audit_error"] = audit_error
            return response
        audit_error = self._audit_job(
            action="worker.job.completed",
            job_id=job_id,
            project=str(job.get("project", "default")),
            metadata={"job_type": job_type},
        )
        response = {"status": "completed", "job": completed}
        if handler_audit_error or audit_error:
            response["audit_error"] = "; ".join(
                error for error in (handler_audit_error, audit_error) if error
            )
        return response

    def _run_with_heartbeat(
        self,
        handler: JobHandler,
        payload: dict[str, Any],
        job: dict[str, Any],
        job_id: str,
        lease_seconds: int,
    ) -> dict[str, Any]:
        """Run a handler while renewing the lease so a long job is not leased out twice."""
        stop = threading.Event()
        interval = max(1.0, max(5, int(lease_seconds)) / 3.0)

        def beat() -> None:
            while not stop.wait(interval):
                try:
                    renewed = self.store.heartbeat_job(
                        job_id, self.worker_id, lease_seconds=lease_seconds
                    )
                    if renewed is None:
                        LOG.warning("Lease no longer held for job %s", job_id)
                        return
                except Exception:  # noqa: BLE001 - a missed beat must not kill the job
                    LOG.exception("Could not renew lease for job %s", job_id)

        thread = threading.Thread(
            target=beat, name=f"job-heartbeat-{job_id[:8]}", daemon=True
        )
        thread.start()
        try:
            return handler(payload, job)
        finally:
            stop.set()
            thread.join(timeout=5)

    def run_forever(
        self,
        *,
        poll_seconds: float = 2.0,
        lease_seconds: int = 300,
        retry_delay_seconds: int = 30,
        max_jobs: int | None = None,
    ) -> dict[str, Any]:
        processed = 0
        if max_jobs is not None and max_jobs <= 0:
            return {
                "status": "stopped",
                "processed": processed,
                "worker_id": self.worker_id,
            }
        backoff = ExponentialBackoff(1.0, 30.0)
        while not self._stop.is_set():
            try:
                result = self.run_once(
                    lease_seconds=lease_seconds, retry_delay_seconds=retry_delay_seconds
                )
            except Exception:  # noqa: BLE001 - a store error must not kill or spin the worker
                self._wait(backoff.next_delay())
                continue
            backoff.reset()
            if result["status"] != "idle":
                processed += 1
            if max_jobs is not None and processed >= max_jobs:
                break
            if result["status"] == "idle":
                self._wait(max(0.1, poll_seconds))
        return {
            "status": "stopped",
            "processed": processed,
            "worker_id": self.worker_id,
        }

    def _wait(self, seconds: float) -> bool:
        """Sleep, waking early on shutdown; true when shutdown was requested."""
        return self._stop.wait(seconds)

    def request_stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        """Stop the loop and close the gateway this runtime created (never an injected one)."""
        self.request_stop()
        if self._owns_gateway:
            self.gateway.close()
            self._owns_gateway = False

    def _science_simulate(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        from openagent.science.service import ScientificService

        parameters = payload.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("parameters must be an object")
        return ScientificService(self.store).simulate_spectrum(
            project=str(job.get("project", "default")),
            owner=_job_owner(payload, job, default=""),
            parameters=parameters,
            job_id=str(job["id"]),
            instrument=str(payload.get("instrument", "spectrograph")),
            worker_id=self.worker_id,
        )

    def _science_experiment(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        from openagent.science.service import ScientificService

        run = ScientificService(self.store).run_simulated_experiment(
            project=str(job.get("project", "default")),
            owner=_job_owner(payload, job, default=""),
            conditions=payload.get("conditions") or [],
            fixed=payload.get("fixed") or {},
            proposal=payload.get("proposal")
            if isinstance(payload.get("proposal"), dict)
            else None,
            job_id=str(job["id"]),
            worker_id=self.worker_id,
        )
        # The job keeps a reference; the measurements live in the run record.
        return {
            "run_id": run["id"],
            "status": run["status"],
            "measured_conditions": run["measured_conditions"],
            "planned_conditions": run["planned_conditions"],
            "simulated": True,
            **({"audit_error": run["audit_error"]} if run.get("audit_error") else {}),
        }

    def _echo(self, payload: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
        return {"echo": payload, "job_id": job["id"]}

    def _workflow_run(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        workflow_id = str(payload.get("workflow_id", "")).strip()
        if not workflow_id:
            raise ValueError("workflow_id is required.")
        stored = self.store.get_workflow(workflow_id)
        if stored is not None and stored["project"] != str(
            job.get("project", "default")
        ):
            raise ValueError(f"Unknown workflow '{workflow_id}'.")
        return WorkflowEngine(self.store, self.gateway).run(
            workflow_id,
            event=payload.get("event")
            if isinstance(payload.get("event"), dict)
            else None,
            allow_network=bool(payload.get("allow_network")),
            dry_run=bool(payload.get("dry_run")),
        )

    def _communication_sync(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        platform = str(payload.get("platform", "email")).strip() or "email"
        sync_payload = (
            payload.get("payload")
            if isinstance(payload.get("payload"), dict)
            else payload
        )
        return CommunicationHub(self.store).sync_connector_resilient(
            platform,
            project=str(job.get("project", "default")),
            owner=_job_owner(payload, job),
            payload=sync_payload,
            allow_external=bool(payload.get("allow_external")),
            max_attempts=int(payload.get("max_attempts", 3)),
        )

    def _calendar_sync(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        provider_id = str(payload.get("provider_id", "")).strip()
        if not provider_id:
            raise ValueError("provider_id is required.")
        calendar = CalendarSystem(self.store)
        manager = CalendarSyncManager(self.store, calendar)
        manager.get_provider(  # KeyError for another project's or owner's provider
            provider_id,
            owner=_job_owner(payload, job, default=""),
            project=str(job.get("project", "default")),
        )
        return manager.run_sync(provider_id)

    def _model_download(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        model_id = str(payload.get("model_id", "")).strip()
        if not model_id:
            raise ValueError("model_id is required.")
        return LocalAIInfrastructure(self.store, self.gateway).download_model(
            model_id,
            allow_network=bool(payload.get("allow_network")),
        )

    def _model_setup(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        return LocalAIInfrastructure(self.store, self.gateway).setup_task_model(
            task=str(payload.get("task", "chat")).strip() or "chat",
            model_name=str(payload.get("model_name", "")).strip(),
            allow_network=bool(payload.get("allow_network")),
            project=str(job.get("project", "default")),
        )

    def _model_quantize(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        model_id = str(payload.get("model_id", "")).strip()
        if not model_id:
            raise ValueError("model_id is required.")
        return LocalAIInfrastructure(self.store, self.gateway).auto_quantize(
            model_id,
            task=str(payload.get("task", "chat")).strip() or "chat",
            target_ram_gb=float(payload["target_ram_gb"])
            if payload.get("target_ram_gb") is not None
            else None,
            quantization_mode=str(payload.get("quantization_mode", "auto")).strip()
            or "auto",
            parameter_count_b=float(payload["parameter_count_b"])
            if payload.get("parameter_count_b") is not None
            else None,
        )

    def _knowledge_ingest(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        title = str(payload.get("title", "")).strip() or "Worker knowledge item"
        content = str(payload.get("content", "")).strip()
        if not content:
            raise ValueError("content is required.")
        event = self.store.add_event(
            ContextEvent(
                title=title,
                content=content,
                type=str(payload.get("type", "knowledge")).strip() or "knowledge",
                source="worker",
                project=str(job.get("project", "default")),
                metadata=payload.get("metadata")
                if isinstance(payload.get("metadata"), dict)
                else {},
            )
        )
        return {"event": event}

    def _scraper_run(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        return WebScraper(self.store).run_due_jobs(
            project=str(job.get("project", "default"))
        )

    def _research_run(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        query = str(payload.get("query", "")).strip()
        if not query:
            raise ValueError("query is required.")
        lifecycle = ResearchLifecycle(self.store)
        session_id = str(payload.get("session_id", "")).strip()
        owner = _job_owner(payload, job, default="") or None
        if session_id:
            known = lifecycle.get(session_id, owner=owner)
            if known is not None and known.get("project") != str(
                job.get("project", "default")
            ):
                raise KeyError(session_id)
            session = lifecycle.start(session_id, owner=owner)
            if session["status"] == "cancelled":
                return session
            lifecycle.checkpoint(
                session_id,
                "collecting",
                25,
                "Searching local knowledge and approved public indexes."
                if bool(payload.get("allow_external"))
                else "Searching local knowledge sources.",
            )
        try:
            result = ResearchEngine(self.store, self.gateway).run(
                query,
                project=str(job.get("project", "default")),
                max_iterations=int(payload.get("max_iterations", 3)),
                allow_external=bool(payload.get("allow_external")),
                provider=str(payload.get("provider", "auto")).strip() or "auto",
                model=str(payload.get("model", "")).strip() or None,
            )
            return (
                lifecycle.complete(session_id, result, owner=owner)
                if session_id
                else result
            )
        except Exception as exc:
            if session_id:
                lifecycle.fail(
                    session_id, stored_error_text(exc, "Research failed."), owner=owner
                )
            raise

    def _tasks_run_due(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        return Scheduler(self.store).run_due(
            project=str(job.get("project", "default")),
            owner=_job_owner(payload, job, default=""),
            limit=int(payload.get("limit", 25)),
        )

    def _finetune_progress(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any]:
        manager = FineTuningManager(self.store)
        job_id = str(payload.get("finetune_job_id", "")).strip()
        if not job_id:
            raise ValueError("finetune_job_id is required.")
        manager.get_job(
            job_id, project=str(job.get("project", "default"))
        )  # KeyError for another project's job
        progress = int(payload.get("progress", 100))
        status = str(payload.get("status", "completed")).strip() or "completed"
        if status == "completed":
            return manager.complete_job(
                job_id,
                metrics=payload.get("metrics")
                if isinstance(payload.get("metrics"), dict)
                else {},
                artifact_path=str(payload.get("artifact_path", "")).strip(),
            )
        return manager.update_job_progress(job_id, progress=progress, status=status)


def _job_owner(
    payload: dict[str, Any], job: dict[str, Any], *, default: str = "local"
) -> str:
    """The owner a job acts for: the account of its project space; a payload owner may not name another account."""
    project = str(job.get("project", "default"))
    requested = str(payload.get("owner", "")).strip()
    if ACCOUNT_SPACE_SEPARATOR not in project:
        return requested or default
    owner = space_owner(project)
    if requested and requested != owner:
        raise PermissionError("The job owner does not match the project's account.")
    return owner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the OpenAgent durable local worker."
    )
    parser.add_argument("--data-dir", default=None, help="OpenAgent data directory.")
    parser.add_argument(
        "--worker-id", default=None, help="Stable worker id to show in leases."
    )
    parser.add_argument(
        "--once", action="store_true", help="Process at most one ready job and exit."
    )
    parser.add_argument(
        "--max-jobs", type=int, default=None, help="Stop after this many non-idle jobs."
    )
    parser.add_argument(
        "--poll-seconds", type=float, default=2.0, help="Polling interval when idle."
    )
    parser.add_argument(
        "--lease-seconds", type=int, default=300, help="Lease duration per job."
    )
    return parser


@cli_entry
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = Path(args.data_dir).expanduser() if args.data_dir else default_home()
    runtime = WorkerRuntime(OpenAgentStore(data_dir), worker_id=args.worker_id)
    try:
        if args.once:
            print(runtime.run_once(lease_seconds=args.lease_seconds))
        else:
            print(
                runtime.run_forever(
                    poll_seconds=args.poll_seconds,
                    lease_seconds=args.lease_seconds,
                    max_jobs=args.max_jobs,
                )
            )
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
