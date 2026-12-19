"""Persistent services for the Scientific AI workspace."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from ..infrastructure.persistence.models import AuditEvent, ContextEvent, utc_now
from .citations import resolve_scientific_citations
from .computing.neural_operator import DeepONet
from .engineering.optimizer import EngineeringOptimizer, beam_problem
from .materials.active_learning import ActiveLearner
from .materials.catalog import (
    analyse_public_materials_dataset,
    import_public_materials_dataset,
)
from .materials.dataset import split_records, validate_records
from .materials.predictor import MaterialPropertyPredictor
from .safety import check_finite_results
from . import simulated_lab
from .instruments import CameraInstrument, SpectrographInstrument
from .verification.scientific_verifier import ScientificVerifier


class ScientificService:
    """Keeps scientific records in the existing project-scoped event store."""

    def __init__(self, store: Any, *, citation_resolver: Any = None) -> None:
        self.store = store
        self.verifier = ScientificVerifier()
        self.citation_resolver = citation_resolver or resolve_scientific_citations

    def simulate_spectrum(
        self,
        *,
        project: str,
        parameters: Mapping[str, Any],
        owner: str = "",
        job_id: str = "",
        instrument: str = "spectrograph",
        worker_id: str | None = None,
    ) -> dict[str, Any]:
        if job_id and not worker_id:
            raise ValueError("queued spectrum measurements require a worker identity")
        if instrument == "spectrograph":
            result = SpectrographInstrument().execute_bounded("measure", parameters)
        elif instrument == "camera":
            result = CameraInstrument().execute_bounded("capture", parameters)
        else:
            raise ValueError("unsupported simulated instrument")
        event_record = ContextEvent(
            title=f"Simulated {instrument} measurement",
            content=json.dumps(result, sort_keys=True),
            type="scientific_simulated_measurement",
            source="scientific-ai",
            project=project,
            metadata={
                "simulated": True,
                "model": result["model"],
                "parameters": result["parameters"],
                "owner": owner,
            },
        )
        if job_id:
            with self.store.session() as connection:
                connection.execute("BEGIN IMMEDIATE")
                job = connection.execute(
                    "SELECT state FROM job_queue WHERE id = ? AND project = ?",
                    (job_id, project),
                ).fetchone()
                if job is None or job["state"] not in {"running", "completed"}:
                    return {"simulated": True, "cancelled": True}
                if worker_id is not None and job["state"] == "running":
                    holder = connection.execute(
                        "SELECT 1 FROM job_locks WHERE job_id = ? AND worker_id = ? AND lease_until > ?",
                        (job_id, worker_id, utc_now()),
                    ).fetchone()
                    if holder is None:
                        return {"simulated": True, "cancelled": True}
                existing = connection.execute(
                    """SELECT id, created_at, content FROM events
                       WHERE project = ? AND type = 'scientific_simulated_measurement'
                         AND json_extract(metadata_json, '$.owner') = ?
                         AND json_extract(metadata_json, '$.job_id') = ?""",
                    (project, owner, job_id),
                ).fetchone()
                if existing is not None:
                    return {
                        "id": existing["id"],
                        "created_at": existing["created_at"],
                        **json.loads(existing["content"]),
                    }
                if job["state"] != "running":
                    return {"simulated": True, "cancelled": True}
                event_record.metadata["job_id"] = job_id
                connection.execute(
                    "INSERT INTO events (id, type, source, project, title, content, metadata_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        event_record.id,
                        event_record.type,
                        event_record.source,
                        event_record.project,
                        event_record.title,
                        event_record.content,
                        json.dumps(event_record.metadata, sort_keys=True),
                        event_record.created_at,
                    ),
                )
                event = event_record.to_record()
                completed = {
                    "id": event["id"],
                    "created_at": event["created_at"],
                    **result,
                }
                connection.execute(
                    "UPDATE job_queue SET state = 'completed', progress = 100, progress_message = 'Completed.', result_json = ?, updated_at = ?, completed_at = ? WHERE id = ? AND state = 'running'",
                    (
                        json.dumps(completed, sort_keys=True),
                        event["created_at"],
                        event["created_at"],
                        job_id,
                    ),
                )
                connection.execute(
                    "UPDATE job_attempts SET state = 'completed', finished_at = ?, result_json = ? WHERE job_id = ? AND state = 'running'",
                    (
                        event["created_at"],
                        json.dumps(completed, sort_keys=True),
                        job_id,
                    ),
                )
                connection.execute("DELETE FROM job_locks WHERE job_id = ?", (job_id,))
        else:
            event = self.store.add_event(event_record)
        audit_error = ""
        try:
            self._audit(
                project,
                "science.simulation.measure",
                event["id"],
                {"simulated": True, "model": result["model"]},
            )
        except Exception as exc:  # noqa: BLE001 - measurement/job transaction already committed
            audit_error = (
                f"Scientific audit event could not be recorded ({type(exc).__name__})."
            )
        return {
            "id": event["id"],
            "created_at": event["created_at"],
            **result,
            **({"_worker_committed": True} if job_id and worker_id is not None else {}),
            **({"audit_error": audit_error} if audit_error else {}),
        }

    def list_simulations(
        self, *, project: str, limit: int = 100, owner: str = ""
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                """SELECT id, created_at, content FROM events
                   WHERE project = ? AND type = 'scientific_simulated_measurement'
                     AND (? = '' OR json_extract(metadata_json, '$.owner') = ?)
                   ORDER BY created_at DESC LIMIT ?""",
                (project, owner, owner, max(1, min(limit, 100))),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                **json.loads(row["content"]),
            }
            for row in rows
        ]

    def proposal_conditions(
        self, *, project: str, proposal_id: str
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """The conditions of a saved experiment proposal, in its ranked order, and a reference to it."""
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT id, content FROM events WHERE id = ? AND project = ? AND type = 'scientific_experiment_proposal'",
                (proposal_id, project),
            ).fetchone()
        if row is None:
            raise LookupError("Experiment proposal not found.")
        record = json.loads(row["content"])
        # "priority" is the planner's ranking input, kept in each candidate's variables;
        # it is not an instrument setting. Any other unknown key is still refused.
        conditions = [
            {
                key: value
                for key, value in (item.get("variables") or {}).items()
                if key != "priority"
            }
            for item in record.get("proposals", [])
            if isinstance(item, dict)
        ]
        return conditions, {"id": row["id"], "goal": str(record.get("goal", ""))}

    def run_simulated_experiment(
        self,
        *,
        project: str,
        owner: str,
        conditions: Sequence[Mapping[str, Any]],
        fixed: Mapping[str, Any],
        job_id: str = "",
        proposal: Mapping[str, Any] | None = None,
        worker_id: str | None = None,
    ) -> dict[str, Any]:
        """Run *conditions* on the simulated laboratory and keep the result.

        Results are always labelled simulated and carry the simulation's model,
        code fingerprint and every setting, so a run can be reproduced exactly.
        A queued run (*job_id*) reports progress per measurement, stops at the
        next measurement once cancelled, keeps what it measured, and is recorded
        once even when its job is retried.
        """
        if job_id and not worker_id:
            raise ValueError("queued scientific experiments require a worker identity")
        plan = simulated_lab.validate_plan(conditions, fixed)
        if job_id:
            with self.store.session() as connection:
                existing = _recorded_experiment(connection, project, owner, job_id)
            if existing is not None:
                return existing

        def lease_owned() -> bool:
            if not job_id or worker_id is None:
                return True
            job = self.store.get_job(job_id)
            lease = job.get("lease") if job else None
            return bool(
                job
                and job.get("state") == "running"
                and isinstance(lease, dict)
                and lease.get("worker_id") == worker_id
                and str(lease.get("lease_until", "")) > utc_now()
            )

        def job_cancelled() -> bool:
            job = self.store.get_job(job_id) if job_id else {"state": "running"}
            return job is None or job.get("state") == "cancelled"

        def cancelled() -> bool:
            return job_cancelled() or not lease_owned()

        def progress(percent: int, message: str) -> None:
            if job_id:
                self.store.update_job_progress(
                    job_id, progress=percent, message=message, worker_id=worker_id
                )

        result = simulated_lab.run_experiment(
            plan, cancelled=cancelled, progress=progress
        )
        # Cancelling releases the lease, so a cancelled job is not a lost one: its measurements are still recorded.
        if not lease_owned() and not job_cancelled():
            raise RuntimeError(
                "Scientific experiment worker lease was lost during execution"
            )
        record = {
            **result,
            "proposal": dict(proposal) if proposal else None,
            "fixed": dict(fixed),
            "conditions": [dict(item) for item in conditions],
        }
        title = (proposal or {}).get(
            "goal"
        ) or f"{len(plan)} condition{'s' if len(plan) != 1 else ''}"
        event_record = ContextEvent(
            title=f"Simulated experiment: {title}",
            content=json.dumps(record, sort_keys=True),
            type="scientific_simulated_experiment",
            source="scientific-ai",
            project=project,
            metadata={
                "simulated": True,
                "owner": owner,
                "job_id": job_id,
                "status": result["status"],
                "model": result["model"],
                "proposal_id": (proposal or {}).get("id", ""),
            },
        )
        if job_id and worker_id is not None:
            with self.store.session() as connection:
                connection.execute("BEGIN IMMEDIATE")
                holder = connection.execute(
                    """SELECT 1 FROM job_queue q LEFT JOIN job_locks l ON l.job_id = q.id
                       WHERE q.id = ? AND q.project = ?
                         AND (q.state = 'cancelled' OR (q.state = 'running' AND l.worker_id = ? AND l.lease_until > ?))""",
                    (job_id, project, worker_id, utc_now()),
                ).fetchone()
                if holder is None:
                    raise RuntimeError(
                        "Scientific experiment worker lease was lost before persistence"
                    )
                existing = _recorded_experiment(connection, project, owner, job_id)
                if existing is not None:
                    return existing
                connection.execute(
                    """INSERT INTO events (id, type, source, project, title, content, metadata_json, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        event_record.id,
                        event_record.type,
                        event_record.source,
                        event_record.project,
                        event_record.title,
                        event_record.content,
                        json.dumps(event_record.metadata, sort_keys=True),
                        event_record.created_at,
                    ),
                )
            event = event_record.to_record()
        else:
            event = self.store.add_event(event_record)
        audit_error = ""
        try:
            self._audit(
                project,
                "science.experiment.simulate",
                event["id"],
                {
                    "simulated": True,
                    "status": result["status"],
                    "measured": result["measured_conditions"],
                },
            )
        except Exception as exc:  # noqa: BLE001 - measurement record already committed
            audit_error = (
                f"Scientific audit event could not be recorded ({type(exc).__name__})."
            )
        return {
            "id": event["id"],
            "created_at": event["created_at"],
            **record,
            **({"audit_error": audit_error} if audit_error else {}),
        }

    def list_simulated_experiments(
        self, *, project: str, owner: str = "", limit: int = 50
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                """SELECT id, created_at, content FROM events
                   WHERE project = ? AND type = 'scientific_simulated_experiment'
                     AND (? = '' OR json_extract(metadata_json, '$.owner') = ?)
                   ORDER BY created_at DESC LIMIT ?""",
                (project, owner, owner, max(1, min(limit, 100))),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                **json.loads(row["content"]),
            }
            for row in rows
        ]

    def remember(
        self,
        *,
        project: str,
        category: str,
        name: str,
        value: Any,
        unit: str = "",
        source: str = "user",
    ) -> dict[str, Any]:
        record = {
            "category": category.strip(),
            "name": name.strip(),
            "value": value,
            "unit": unit.strip(),
            "source": source.strip() or "user",
        }
        if not record["category"] or not record["name"]:
            raise ValueError("category and name are required")
        event = self.store.add_event(
            ContextEvent(
                title=f"Scientific memory: {record['name']}",
                content=json.dumps(record, sort_keys=True, default=str),
                type="scientific_memory",
                source="scientific-ai",
                project=project,
                metadata=record,
            )
        )
        self._audit(
            project,
            "science.memory.create",
            event["id"],
            {"category": record["category"]},
        )
        return event

    def list_memory(self, *, project: str, limit: int = 200) -> list[dict[str, Any]]:
        return [
            event
            for event in self.store.list_events(
                limit=min(500, max(1, limit)), project=project
            )
            if event.get("type") == "scientific_memory"
        ]

    def save_experiment_proposal(
        self,
        *,
        project: str,
        goal: str,
        candidates: Sequence[Mapping[str, Any]],
        proposals: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        record = {
            "goal": goal.strip(),
            "status": "proposed",
            "execution_status": "not_started",
            "candidates": [dict(item) for item in candidates],
            "proposals": [dict(item) for item in proposals],
        }
        event = self.store.add_event(
            ContextEvent(
                title=f"Experiment proposal: {record['goal'] or 'Scientific objective'}",
                content=json.dumps(record, sort_keys=True, default=str),
                type="scientific_experiment_proposal",
                source="scientific-ai",
                project=project,
                metadata={
                    "status": record["status"],
                    "proposal_count": len(record["proposals"]),
                },
            )
        )
        self._audit(
            project,
            "science.experiment.propose",
            event["id"],
            {"proposal_count": len(record["proposals"])},
        )
        return {**event, **record}

    def list_experiment_proposals(
        self, *, project: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        events = self.store.list_events(
            limit=min(500, max(1, limit * 5)), project=project
        )
        proposals = []
        for event in events:
            if event.get("type") != "scientific_experiment_proposal":
                continue
            try:
                record = json.loads(str(event.get("content", "{}")))
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(record, dict):
                continue
            proposals.append(
                {
                    "id": event.get("id"),
                    "title": event.get("title"),
                    "created_at": event.get("created_at"),
                    "status": record.get("status", "proposed"),
                    "execution_status": record.get("execution_status", "not_started"),
                    "goal": record.get("goal", ""),
                    "candidates": record.get("candidates", []),
                    "proposals": record.get("proposals", []),
                }
            )
            if len(proposals) >= max(1, min(int(limit), 500)):
                break
        return proposals

    def save_execution_result(
        self, *, project: str, result: Mapping[str, Any], code_sha256: str
    ) -> dict[str, Any]:
        """Persist an actual bounded code-run result without storing source code."""
        status = str(result.get("status", "failed"))[:40]
        record = {
            "status": status,
            "returncode": int(result.get("returncode", 1)),
            "elapsed_ms": max(0.0, float(result.get("elapsed_ms", 0.0))),
            "attempts": max(0, int(result.get("attempts", 0))),
            "peak_memory_bytes": max(0, int(result.get("peak_memory_bytes", 0))),
            "stdout": str(result.get("stdout", ""))[:20_000],
            "stderr": str(result.get("stderr", ""))[:20_000],
            "code_sha256": code_sha256[:64],
        }
        event = self.store.add_event(
            ContextEvent(
                title=f"Scientific execution: {status}",
                content=json.dumps(record, sort_keys=True),
                type="scientific_execution",
                source="scientific-ai",
                project=project,
                metadata={
                    "status": status,
                    "returncode": record["returncode"],
                    "code_sha256": record["code_sha256"],
                },
            )
        )
        self._audit(
            project,
            "science.execution.record",
            str(event["id"]),
            {"status": status, "returncode": record["returncode"]},
        )
        return {"id": event["id"], "created_at": event.get("created_at"), **record}

    def list_execution_results(
        self, *, project: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        events = self.store.list_events(
            limit=min(500, max(1, limit * 5)), project=project
        )
        records: list[dict[str, Any]] = []
        for event in events:
            if event.get("type") != "scientific_execution":
                continue
            try:
                record = json.loads(str(event.get("content", "{}")))
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(record, dict):
                continue
            records.append(
                {"id": event.get("id"), "created_at": event.get("created_at"), **record}
            )
            if len(records) >= max(1, min(int(limit), 500)):
                break
        return records

    def save_material_dataset(
        self,
        *,
        project: str,
        name: str,
        target: str,
        records: Sequence[dict[str, Any]],
        source: str = "upload",
    ) -> dict[str, Any]:
        validated = validate_records(records, target=target)
        numeric_columns = sorted(
            {
                key
                for row in validated
                for key, value in row.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        )
        payload = {
            "name": name.strip() or "Materials dataset",
            "target": target,
            "records": validated,
            "numeric_columns": numeric_columns,
            "source": source,
        }
        event = self.store.add_event(
            ContextEvent(
                title=f"Materials dataset: {payload['name']}",
                content=json.dumps(payload, sort_keys=True, default=str),
                type="scientific_material_dataset",
                source="scientific-ai",
                project=project,
                metadata={
                    "name": payload["name"],
                    "target": target,
                    "rows": len(validated),
                    "numeric_columns": numeric_columns,
                    "source": source,
                },
            )
        )
        self._audit(
            project,
            "science.materials.dataset.create",
            event["id"],
            {"rows": len(validated), "target": target},
        )
        return {
            "dataset": event,
            "summary": {
                "rows": len(validated),
                "target": target,
                "numeric_columns": numeric_columns,
            },
            "records": validated,
        }

    def list_material_datasets(
        self, *, project: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        return [
            event
            for event in self.store.list_events(
                limit=min(500, max(1, limit)), project=project
            )
            if event.get("type") == "scientific_material_dataset"
        ]

    def import_public_material_dataset(
        self,
        *,
        project: str,
        dataset_id: str,
        allow_external: bool,
        license_accepted: bool,
    ) -> dict[str, Any]:
        imported = import_public_materials_dataset(
            dataset_id,
            allow_external=allow_external,
            license_accepted=license_accepted,
        )
        provenance = imported["provenance"]
        saved = self.save_material_dataset(
            project=project,
            name=str(provenance["title"]),
            target=str(imported["target"]),
            records=imported["records"],
            source=str(provenance["source_url"]),
        )
        self._audit(
            project,
            "science.materials.catalog.import",
            dataset_id,
            {
                "rows": saved["summary"]["rows"],
                "sha256": provenance["verified_sha256"],
                "license": provenance["license_id"],
                "network_approved": True,
            },
        )
        return {
            "status": "imported",
            "dataset": saved["dataset"],
            "summary": saved["summary"],
            "provenance": provenance,
            "privacy_boundary": imported["privacy_boundary"],
        }

    def analyse_public_material_dataset(
        self,
        *,
        project: str,
        dataset_id: str,
        allow_external: bool,
        license_accepted: bool,
        seed: int = 31,
    ) -> dict[str, Any]:
        report = analyse_public_materials_dataset(
            dataset_id,
            allow_external=allow_external,
            license_accepted=license_accepted,
            seed=seed,
        )
        provenance = report["provenance"]
        self._audit(
            project,
            "science.materials.catalog.analyse",
            dataset_id,
            {
                "rows": report["rows"],
                "training_rows": report["training_rows"],
                "test_rows": report["test_rows"],
                "seed": seed,
                "sha256": provenance["verified_sha256"],
                "license": provenance["license_id"],
                "network_approved": True,
            },
        )
        return report

    def train_deeponet(
        self,
        *,
        project: str,
        inputs: Sequence[Sequence[float]],
        outputs: Sequence[Sequence[float]],
        evaluation_inputs: Sequence[Sequence[float]] = (),
        evaluation_outputs: Sequence[Sequence[float]] = (),
        backend: str = "auto",
        hidden: int = 48,
        basis: int = 24,
        epochs: int = 350,
        seed: int = 7,
    ) -> dict[str, Any]:
        """Train and evaluate one real branch/trunk operator in-process."""

        model = DeepONet(
            backend=backend, hidden=hidden, basis=basis, epochs=epochs, seed=seed
        )
        training = model.fit(inputs, outputs)
        if bool(evaluation_inputs) != bool(evaluation_outputs):
            raise ValueError(
                "evaluation_inputs and evaluation_outputs must be supplied together"
            )
        test_inputs = evaluation_inputs or inputs
        test_outputs = evaluation_outputs or outputs
        evaluation = model.evaluate(test_inputs, test_outputs)
        predictions = [model.predict(row) for row in test_inputs]
        report = {
            "status": "completed",
            "operator": "DeepONet",
            "training": training,
            "evaluation": evaluation,
            "evaluation_scope": "held-out" if evaluation_inputs else "training",
            "predictions": predictions,
            "progress": [
                {"stage": "validate", "status": "completed", "samples": len(inputs)},
                {
                    "stage": "train",
                    "status": "completed",
                    "backend": training["backend"],
                },
                {
                    "stage": "evaluate",
                    "status": "completed",
                    "samples": len(test_inputs),
                },
                {"stage": "report", "status": "completed"},
            ],
            "provenance": {
                "implementation": training["implementation"],
                "backend": training["backend"],
                "seed": seed,
                "external_network": False,
            },
            "privacy_boundary": "Training data and operator evaluation remain in the local OpenAgent process.",
        }
        self._audit(
            project,
            "science.deeponet.train",
            "DeepONet",
            {
                "training_samples": len(inputs),
                "evaluation_samples": len(test_inputs),
                "backend": training["backend"],
                "relative_rmse": evaluation["relative_rmse"],
            },
        )
        return report

    def optimize_engineering(
        self,
        *,
        project: str,
        method: str = "random",
        iterations: int = 800,
        stress_limit: float = 250e6,
        deflection_limit: float = 0.005,
        benchmark: bool = False,
    ) -> dict[str, Any]:
        optimizer = EngineeringOptimizer(iterations=iterations, method=method)
        problem = beam_problem(
            stress_limit=stress_limit, deflection_limit=deflection_limit
        )
        result = optimizer.benchmark(problem) if benchmark else optimizer.solve(problem)
        output = {
            "status": "completed",
            "problem": "cantilever_beam",
            "requested_method": method,
            "available_methods": ["random", "differential_evolution", "minimize"],
            "benchmark": benchmark,
            "result": result,
            "privacy_boundary": "Optimisation runs locally and does not call an external solver.",
        }
        self._audit(
            project,
            "science.engineering.optimize",
            "cantilever-beam",
            {
                "method": method,
                "iterations": iterations,
                "benchmark": benchmark,
            },
        )
        return output

    def analyse_materials(
        self,
        *,
        project: str,
        records: Sequence[dict[str, Any]],
        target: str,
        candidates: Sequence[Mapping[str, float]] = (),
        maximize: bool = True,
    ) -> dict[str, Any]:
        validated = validate_records(records, target=target)
        progress: list[dict[str, Any]] = [
            {"stage": "validate", "status": "completed", "rows": len(validated)}
        ]
        training = validated
        held_out: list[dict[str, Any]] = []
        if len(validated) >= 5:
            training, held_out = split_records(validated)
        predictor = MaterialPropertyPredictor()
        fit = predictor.fit(training, target=target)
        progress.append(
            {
                "stage": "fit",
                "status": "completed",
                "rows": len(training),
                "model": fit["model"],
            }
        )
        test_metrics = predictor.evaluate(held_out) if held_out else None
        progress.append(
            {
                "stage": "evaluate",
                "status": "completed" if held_out else "not_applicable",
                "rows": len(held_out),
                "reason": "At least five rows are required for a held-out split."
                if not held_out
                else "",
            }
        )
        source_candidates = list(candidates) or [
            {
                key: float(value)
                for key, value in row.items()
                if key != target and isinstance(value, (int, float))
            }
            for row in validated
        ]
        ranked = predictor.rank_candidates(source_candidates, maximize=maximize)
        experiments = ActiveLearner().select(
            predictor, source_candidates, count=min(5, len(source_candidates))
        )
        progress.append(
            {
                "stage": "rank",
                "status": "completed",
                "candidates": len(source_candidates),
            }
        )
        chart = [
            {
                "label": f"Candidate {index + 1}",
                "prediction": float(item["prediction"]),
                "uncertainty": float(item["uncertainty"]),
            }
            for index, item in enumerate(ranked)
        ]
        verification = self.verifier.verify({"fit": fit, "ranked": ranked})
        progress.append(
            {"stage": "verify", "status": "completed", "passed": verification.passed}
        )
        report = {
            "status": "completed",
            "target": target,
            "rows": len(validated),
            "training_rows": len(training),
            "test_rows": len(held_out),
            "test_metrics": test_metrics,
            "model": fit["model"],
            "uncertainty": fit["uncertainty_note"],
            "best_candidate": ranked[0] if ranked else None,
            "limitations": [
                "Predictions are produced by a transparent ridge bootstrap baseline.",
                "Uncertainty is a model-disagreement and distribution-distance indicator, not a calibrated probability.",
            ],
        }
        output = {
            "fit": fit,
            "ranked_candidates": ranked,
            "next_experiments": experiments,
            "chart": chart,
            "verification": verification.to_dict(),
            "progress": progress,
            "report": report,
        }
        self._audit(
            project,
            "science.materials.analyse",
            target,
            {
                "rows": len(validated),
                "candidates": len(source_candidates),
                "passed": verification.passed,
            },
        )
        return output

    @staticmethod
    def serialize_agent_run(run: Mapping[str, Any]) -> dict[str, Any]:
        """Expose planner and verification provenance without changing the agent record."""

        metadata = (
            run.get("metadata") if isinstance(run.get("metadata"), Mapping) else {}
        )
        science = (
            metadata.get("science")
            if isinstance(metadata.get("science"), Mapping)
            else {}
        )
        plan = science.get("plan") if isinstance(science.get("plan"), Mapping) else {}
        verification = (
            science.get("verification")
            if isinstance(science.get("verification"), Mapping)
            else {}
        )
        return {
            "run": dict(run),
            "provenance": {
                "planner": plan.get("source", "unknown"),
                "workflow": science.get("workflow", plan.get("workflow", "")),
                "external_network": bool(metadata.get("external_network", False)),
                "context_items": len(run.get("context_used", []))
                if isinstance(run.get("context_used"), list)
                else 0,
            },
            "verification_evidence": [
                dict(item.get("evidence", {}))
                for item in verification.get("findings", [])
                if isinstance(item, Mapping)
                and isinstance(item.get("evidence"), Mapping)
            ],
        }

    def verify(self, *, project: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        values = (
            payload.get("values") if isinstance(payload.get("values"), list) else None
        )
        residuals = (
            payload.get("residuals")
            if isinstance(payload.get("residuals"), list)
            else None
        )
        units = payload.get("units") if isinstance(payload.get("units"), dict) else None
        constraints = (
            payload.get("constraints")
            if isinstance(payload.get("constraints"), list)
            else None
        )
        result = (
            payload.get("result")
            if isinstance(payload.get("result"), dict)
            else dict(payload)
        )
        equations = (
            payload.get("equations")
            if isinstance(payload.get("equations"), list)
            else None
        )
        claims = (
            payload.get("claims") if isinstance(payload.get("claims"), list) else None
        )
        evidence_records = payload.get("evidence")
        evidence = (
            evidence_records
            if isinstance(evidence_records, (Mapping, list, tuple))
            else None
        )
        scientific = self.verifier.verify(
            result,
            values=values,
            residuals=residuals,
            units=units,
            constraints=constraints,
            equations=equations,
            claims=claims,
            evidence=evidence,
        )
        citations = (
            payload.get("citations", [])
            if isinstance(payload.get("citations"), list)
            else []
        )
        numeric_map = {
            str(key): float(value)
            for key, value in result.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        citation_provenance = self._verify_citation_provenance(
            citations,
            approved=payload.get("external_citation_lookup_approved") is True,
        )
        claim_finding = next(
            (
                item
                for item in scientific.findings
                if item.check == "claim_evidence_provenance"
            ),
            None,
        )
        supported_claims = {
            "status": "verified"
            if claim_finding and claim_finding.passed
            else "unverified"
            if claim_finding
            else "not_applicable",
            "passed": claim_finding.passed if claim_finding else True,
            "method": "structured-provenance",
            "evidence": dict(claim_finding.evidence) if claim_finding else {},
        }
        safety = {
            "consistency": check_finite_results(numeric_map),
            "citation_provenance": citation_provenance,
            # Retain the established keys with stronger structured semantics.
            "citations": dict(citation_provenance),
            "supported_claims": supported_claims,
        }
        passed = (
            scientific.passed
            and bool(safety["consistency"].get("passed"))
            and safety["citation_provenance"]["status"]
            in {"verified", "not_applicable"}
        )
        evidence_checks = [
            {
                "check": finding.check,
                "passed": finding.passed,
                "evidence": dict(finding.evidence),
            }
            for finding in scientific.findings
        ]
        evidence_checks.extend(
            {"check": name, "passed": bool(item.get("passed")), "evidence": dict(item)}
            for name, item in safety.items()
        )
        provenance_checks = [
            item for item in evidence_checks if "provenance" in item["check"]
        ]
        self._audit(
            project,
            "science.verify",
            "scientific-result",
            {
                "passed": passed,
                "score": scientific.score,
                "citation_status": safety["citation_provenance"]["status"],
            },
        )
        return {
            "passed": passed,
            "scientific": scientific.to_dict(),
            "safety": safety,
            "evidence": evidence_checks,
            "provenance_checks": provenance_checks,
        }

    def _verify_citation_provenance(
        self, citations: Sequence[Any], *, approved: bool
    ) -> dict[str, Any]:
        if not citations:
            return {
                "status": "not_applicable",
                "passed": True,
                "citations_checked": 0,
                "external_lookup": False,
                "reason": "No citations were supplied.",
            }
        normalized = [dict(item) for item in citations if isinstance(item, Mapping)]
        malformed = [
            index
            for index, item in enumerate(normalized)
            if not str(item.get("id", "")).strip()
            or not str(
                item.get("doi") or item.get("source") or item.get("url") or ""
            ).strip()
        ]
        if len(normalized) != len(citations) or malformed:
            return {
                "status": "unverified",
                "passed": False,
                "citations_checked": len(normalized),
                "external_lookup": False,
                "reason": "Citations must be structured objects with id and source or url fields.",
                "malformed_indexes": malformed,
            }
        if not approved:
            return {
                "status": "unverified",
                "passed": False,
                "citations_checked": len(normalized),
                "external_lookup": False,
                "reason": "External citation lookup was not explicitly approved.",
                "citations": normalized,
            }
        if not callable(self.citation_resolver):
            return {
                "status": "unverified",
                "passed": False,
                "citations_checked": len(normalized),
                "external_lookup": False,
                "reason": "No approved citation resolver is configured.",
                "citations": normalized,
            }
        try:
            resolved = self.citation_resolver(normalized)
        except Exception as exc:
            return {
                "status": "unverified",
                "passed": False,
                "citations_checked": len(normalized),
                "external_lookup": True,
                "reason": f"The configured citation resolver failed ({type(exc).__name__}).",
                "citations": normalized,
            }
        if not isinstance(resolved, Mapping):
            raise ValueError("citation resolver must return a mapping")
        records = (
            resolved.get("citations")
            if isinstance(resolved.get("citations"), list)
            else []
        )
        verified = bool(resolved.get("verified")) and len(records) == len(normalized)
        return {
            "status": "verified" if verified else "unverified",
            "passed": verified,
            "citations_checked": len(normalized),
            "external_lookup": True,
            "resolver": str(resolved.get("resolver", "configured")),
            "citations": records,
            "reason": str(resolved.get("reason", "")),
            "claim_entailment_checked": False,
            "network_policy": dict(resolved.get("network_policy", {}))
            if isinstance(resolved.get("network_policy"), Mapping)
            else {},
        }

    def _audit(
        self, project: str, action: str, resource: str, metadata: dict[str, Any]
    ) -> None:
        self.store.add_audit_event(
            AuditEvent(
                actor="scientific-agent",
                action=action,
                resource=resource,
                project=project,
                metadata=metadata,
            )
        )


def _recorded_experiment(
    connection: Any, project: str, owner: str, job_id: str
) -> dict[str, Any] | None:
    """The run already recorded for a job; a cancelled partial run does not stop a retry from measuring again."""
    row = connection.execute(
        """SELECT id, created_at, content FROM events
           WHERE project = ? AND type = 'scientific_simulated_experiment'
             AND json_extract(metadata_json, '$.owner') = ?
             AND json_extract(metadata_json, '$.job_id') = ?
             AND NOT (json_extract(metadata_json, '$.status') = 'cancelled'
                      AND EXISTS (SELECT 1 FROM job_queue WHERE id = ? AND state = 'running'))""",
        (project, owner, job_id, job_id),
    ).fetchone()
    return (
        None
        if row is None
        else {
            "id": row["id"],
            "created_at": row["created_at"],
            **json.loads(row["content"]),
        }
    )
