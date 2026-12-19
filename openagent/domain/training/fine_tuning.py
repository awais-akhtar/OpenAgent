"""Fine-tuning and LoRA adapter management for local AI models.

Manages the full lifecycle of fine-tuning jobs and LoRA adapters:
- Training dataset curation and validation
- Fine-tuning job scheduling (delegates to Ollama/llama.cpp backends)
- LoRA adapter storage, versioning, activation
- Training progress tracking
- Evaluation / benchmarking post-training
- Export in GGUF / safetensors format descriptors

Privacy: all training data stays local; no gradient or model data
leaves the machine unless the user explicitly exports and shares.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import threading
from openagent.infrastructure.persistence.owner_space import carry_account
from openagent.adaptive_engine.residency.nvme_storage import require_nvme_path
from openagent.domain.training.finetune_cpu_engine import (
    TrainingCancelled,
    run_cpu_finetune,
)
from openagent.infrastructure.persistence.models import AuditEvent, unique_id, utc_now
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.hashing import sha256_hex


class FineTuningError(RuntimeError):
    """Raised when a fine-tuning operation fails or is misconfigured."""


class FineTuningManager:
    """Manages fine-tuning jobs and LoRA adapters for local models."""

    def __init__(self, store: OpenAgentStore) -> None:
        self.store = store
        self._job_transition_lock = threading.RLock()
        self.finetune_root = (store.data_dir / "finetune").resolve()
        self.finetune_root.mkdir(parents=True, exist_ok=True)
        self.initialize()
        self._seed_templates()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        self.store.initialize()

    def _seed_templates(self) -> None:
        """Seed common fine-tuning config templates."""
        now = utc_now()
        templates = [
            {
                "id": "lora-fast",
                "name": "LoRA Fast",
                "method": "lora",
                "description": "Quick LoRA fine-tune — good for instruction following.",
                "use_case": "instruction",
                "config": {
                    "epochs": 3,
                    "lr": 2e-4,
                    "rank": 8,
                    "alpha": 16,
                    "batch_size": 4,
                    "max_seq_len": 512,
                },
            },
            {
                "id": "lora-quality",
                "name": "LoRA Quality",
                "method": "lora",
                "description": "Higher quality LoRA — slower but more accurate.",
                "use_case": "general",
                "config": {
                    "epochs": 5,
                    "lr": 1e-4,
                    "rank": 32,
                    "alpha": 64,
                    "batch_size": 2,
                    "max_seq_len": 2048,
                },
            },
            {
                "id": "qlora-4bit",
                "name": "QLoRA 4-bit",
                "method": "qlora",
                "description": "4-bit quantized LoRA — minimal VRAM required.",
                "use_case": "low-resource",
                "config": {
                    "epochs": 3,
                    "lr": 2e-4,
                    "rank": 16,
                    "alpha": 32,
                    "bits": 4,
                    "batch_size": 4,
                    "max_seq_len": 1024,
                },
            },
            {
                "id": "full-finetune",
                "name": "Full Fine-tune",
                "method": "full",
                "description": "Full model fine-tuning — highest accuracy, large GPU required.",
                "use_case": "specialized",
                "config": {
                    "epochs": 2,
                    "lr": 5e-5,
                    "batch_size": 1,
                    "max_seq_len": 4096,
                },
            },
        ]
        with self.store.session() as conn:
            for t in templates:
                conn.execute(
                    "INSERT OR IGNORE INTO finetune_templates VALUES(?,?,?,?,?,?,?)",
                    (
                        t["id"],
                        t["name"],
                        t["description"],
                        t["method"],
                        json.dumps(t["config"]),
                        t["use_case"],
                        now,
                    ),
                )

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------

    def create_dataset(
        self,
        name: str,
        *,
        project: str = "default",
        description: str = "",
        format: str = "jsonl",
        split_train: float = 0.9,
    ) -> dict[str, Any]:
        if not name.strip():
            raise ValueError("Dataset name is required.")
        if not math.isfinite(split_train) or not 0.0 <= split_train <= 1.0:
            raise ValueError("split_train must be a finite value from 0 to 1.")
        now = utc_now()
        ds_id = unique_id("ds", project, name)
        stored_path = str(self.finetune_root / f"{ds_id}.jsonl")
        with self.store.session() as conn:
            conn.execute(
                "INSERT INTO finetune_datasets VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    ds_id,
                    project,
                    name.strip(),
                    description,
                    format,
                    0,
                    split_train,
                    1.0 - split_train,
                    stored_path,
                    "{}",
                    now,
                    now,
                ),
            )
        return self.get_dataset(ds_id)

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        with self.store.session() as conn:
            row = conn.execute(
                "SELECT id,project,name,description,format,num_examples,split_train,"
                "split_val,stored_path,metadata_json,created_at,updated_at "
                "FROM finetune_datasets WHERE id=?",
                (dataset_id,),
            ).fetchone()
        if not row:
            raise KeyError(f"Dataset not found: {dataset_id}")
        return {
            "id": row[0],
            "project": row[1],
            "name": row[2],
            "description": row[3],
            "format": row[4],
            "num_examples": row[5],
            "split_train": row[6],
            "split_val": row[7],
            "stored_path": row[8],
            "metadata": json.loads(row[9] or "{}"),
            "created_at": row[10],
            "updated_at": row[11],
        }

    def add_example(
        self,
        dataset_id: str,
        user_input: str,
        assistant_output: str,
        *,
        project: str = "default",
        system_prompt: str = "",
        quality_score: float = 1.0,
    ) -> dict[str, Any]:
        if not user_input.strip() or not assistant_output.strip():
            raise ValueError("user_input and assistant_output are required.")
        if not math.isfinite(quality_score) or not 0.0 <= quality_score <= 1.0:
            raise ValueError("quality_score must be a finite value from 0 to 1.")
        now = utc_now()
        ex_id = unique_id("ex", dataset_id, user_input[:32])
        with self.store.session() as conn:
            dataset = conn.execute(
                "SELECT split_train FROM finetune_datasets WHERE id=? AND project=?",
                (dataset_id, project),
            ).fetchone()
            if not dataset:
                raise KeyError(f"Dataset not found in project: {dataset_id}")
            # Python's built-in hash is randomized per process, and the dataset
            # split_train setting must control the actual persisted split.
            bucket = (
                int.from_bytes(
                    hashlib.sha256(ex_id.encode("ascii")).digest()[:8], "big"
                )
                / 2**64
            )
            split = "train" if bucket < float(dataset[0]) else "val"
            conn.execute(
                "INSERT INTO finetune_examples VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    ex_id,
                    dataset_id,
                    project,
                    system_prompt,
                    user_input,
                    assistant_output,
                    split,
                    quality_score,
                    "{}",
                    now,
                ),
            )
            conn.execute(
                "UPDATE finetune_datasets SET num_examples=num_examples+1, updated_at=? WHERE id=?",
                (now, dataset_id),
            )
        return {"id": ex_id, "dataset_id": dataset_id, "split": split}

    def list_datasets(self, *, project: str = "default") -> list[dict[str, Any]]:
        with self.store.session() as conn:
            rows = conn.execute(
                "SELECT id,project,name,description,format,num_examples,split_train,"
                "split_val,stored_path,metadata_json,created_at,updated_at "
                "FROM finetune_datasets WHERE project=? ORDER BY created_at DESC",
                (project,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "project": r[1],
                "name": r[2],
                "description": r[3],
                "format": r[4],
                "num_examples": r[5],
                "split_train": r[6],
                "split_val": r[7],
                "stored_path": r[8],
                "metadata": json.loads(r[9] or "{}"),
                "created_at": r[10],
                "updated_at": r[11],
            }
            for r in rows
        ]

    def export_dataset_jsonl(self, dataset_id: str) -> str:
        """Export dataset examples as JSONL string (chat format)."""
        with self.store.session() as conn:
            rows = conn.execute(
                "SELECT system_prompt, user_input, assistant_output "
                "FROM finetune_examples WHERE dataset_id=? AND split='train'",
                (dataset_id,),
            ).fetchall()
        lines = []
        for row in rows:
            messages: list[dict[str, str]] = []
            if row[0]:
                messages.append({"role": "system", "content": row[0]})
            messages.append({"role": "user", "content": row[1]})
            messages.append({"role": "assistant", "content": row[2]})
            lines.append(json.dumps({"messages": messages}))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Fine-tuning jobs
    # ------------------------------------------------------------------

    def create_job(
        self,
        dataset_id: str,
        base_model: str,
        *,
        project: str = "default",
        method: str = "lora",
        config: dict[str, Any] | None = None,
        template_id: str = "",
    ) -> dict[str, Any]:
        if not base_model.strip():
            raise ValueError("base_model is required.")
        with self.store.session() as conn:
            if not conn.execute(
                "SELECT 1 FROM finetune_datasets WHERE id=? AND project=?",
                (dataset_id, project),
            ).fetchone():
                raise KeyError(f"Dataset not found in project: {dataset_id}")
        # Merge template config
        merged_config: dict[str, Any] = {
            "epochs": 3,
            "lr": 2e-4,
            "rank": 16,
            "alpha": 32,
            "batch_size": 4,
            "max_seq_len": 512,
        }
        if template_id:
            with self.store.session() as conn:
                trow = conn.execute(
                    "SELECT config_json, method FROM finetune_templates WHERE id=?",
                    (template_id,),
                ).fetchone()
            if trow:
                merged_config.update(json.loads(trow[0] or "{}"))
                if not method or method == "lora":
                    method = trow[1]
        if config:
            merged_config.update(config)
        validate_job_config(merged_config)

        now = utc_now()
        job_id = unique_id("job", project, dataset_id, base_model)
        with self.store.session() as conn:
            conn.execute(
                "INSERT INTO finetune_jobs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job_id,
                    project,
                    dataset_id,
                    base_model,
                    method,
                    "queued",
                    json.dumps(merged_config),
                    0.0,
                    0.0,
                    "",
                    "",
                    "",
                    "",
                    now,
                    now,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="finetune",
                action="finetune.job.create",
                resource=f"finetune:job:create:{job_id}",
                project=project,
                metadata={"job_id": job_id, "base_model": base_model, "method": method},
            )
        )
        return self.get_job(job_id)

    def get_job(self, job_id: str, *, project: str | None = None) -> dict[str, Any]:
        """Return a job, optionally enforcing its project namespace."""
        with self.store.session() as conn:
            query = (
                "SELECT id,project,dataset_id,base_model,method,status,config_json,"
                "progress,current_loss,output_adapter_id,error_message,"
                "started_at,completed_at,created_at,updated_at "
                "FROM finetune_jobs WHERE id=?"
            )
            params: tuple[Any, ...] = (job_id,)
            if project is not None:
                query += " AND project=?"
                params += (project,)
            row = conn.execute(query, params).fetchone()
        if not row:
            raise KeyError(f"Job not found: {job_id}")
        return {
            "id": row[0],
            "project": row[1],
            "dataset_id": row[2],
            "base_model": row[3],
            "method": row[4],
            "status": row[5],
            "config": json.loads(row[6] or "{}"),
            "progress": row[7],
            "current_loss": row[8],
            "output_adapter_id": row[9],
            "error_message": row[10],
            "started_at": row[11],
            "completed_at": row[12],
            "created_at": row[13],
            "updated_at": row[14],
        }

    def list_jobs(self, *, project: str = "default") -> list[dict[str, Any]]:
        with self.store.session() as conn:
            rows = conn.execute(
                "SELECT id FROM finetune_jobs WHERE project=? ORDER BY created_at DESC LIMIT 50",
                (project,),
            ).fetchall()
        return [self.get_job(r[0]) for r in rows]

    def cancel_queued_job(
        self, job_id: str, *, project: str = "default"
    ) -> dict[str, Any]:
        """Cancel a queued job or request cooperative cancellation of a running job."""
        now = utc_now()
        with self._job_transition_lock, self.store.session() as conn:
            row = conn.execute(
                "SELECT status FROM finetune_jobs WHERE id=? AND project=?",
                (job_id, project),
            ).fetchone()
            if not row:
                raise KeyError(f"Job not found: {job_id}")
            current = str(row[0])
            if current == "cancelling":
                return self.get_job(job_id, project=project)
            if current not in ("queued", "running"):
                raise FineTuningError(
                    f"Only queued or running jobs can be cancelled; current status is {current}."
                )
            next_status = "cancelled" if current == "queued" else "cancelling"
            updated = conn.execute(
                "UPDATE finetune_jobs SET status=?, completed_at=?, updated_at=? "
                "WHERE id=? AND project=? AND status=?",
                (
                    next_status,
                    now if next_status == "cancelled" else "",
                    now,
                    job_id,
                    project,
                    current,
                ),
            )
            if updated.rowcount != 1:
                raise FineTuningError(
                    "Job status changed before cancellation could be recorded."
                )
        self.store.add_audit_event(
            AuditEvent(
                actor="finetune",
                action="finetune.job.cancel",
                resource=f"finetune:job:{job_id}",
                project=project,
                metadata={"job_id": job_id, "status": next_status},
            )
        )
        return self.get_job(job_id, project=project)

    def _job_cancel_requested(self, job_id: str, project: str) -> bool:
        try:
            return self.get_job(job_id, project=project)["status"] in {
                "cancelling",
                "cancelled",
            }
        except KeyError:
            return True

    def _finish_job_cancelled(self, job_id: str, project: str) -> dict[str, Any]:
        now = utc_now()
        with self._job_transition_lock, self.store.session() as conn:
            conn.execute(
                "UPDATE finetune_jobs SET status='cancelled', completed_at=?, updated_at=? "
                "WHERE id=? AND project=? AND status IN ('queued','cancelling')",
                (now, now, job_id, project),
            )
        return self.get_job(job_id, project=project)

    def update_job_progress(
        self,
        job_id: str,
        progress: float,
        *,
        loss: float = 0.0,
        status: str = "running",
    ) -> dict[str, Any]:
        now = utc_now()
        with self.store.session() as conn:
            updated = conn.execute(
                "UPDATE finetune_jobs SET progress=?, current_loss=?, status=?, "
                "started_at=CASE WHEN started_at='' THEN ? ELSE started_at END, "
                "updated_at=? WHERE id=? AND status IN ('queued','running')",
                (max(0.0, min(1.0, progress)), loss, status, now, now, job_id),
            )
        if updated.rowcount != 1 and self.get_job(job_id)["status"] not in {
            "cancelling",
            "cancelled",
        }:
            raise FineTuningError("Job is no longer active; progress was not updated.")
        return self.get_job(job_id)

    def complete_job(
        self,
        job_id: str,
        *,
        adapter_id: str = "",
        error: str = "",
        metrics: dict[str, Any] | None = None,
        artifact_path: str = "",
    ) -> dict[str, Any]:
        """Finish a job.

        ``metrics`` and ``artifact_path`` are what the durable worker's
        ``finetune.progress`` job sends; without them that call raised
        TypeError. A reported artifact is registered as the job's adapter.
        """
        now = utc_now()
        status = "failed" if error else "completed"
        registered_here = False
        with self._job_transition_lock:
            artifact_path = str(artifact_path or "").strip()
            if artifact_path and not adapter_id and not error:
                job = self.get_job(job_id)
                if job["status"] in ("queued", "running"):
                    eval_score = 0.0
                    if isinstance(metrics, dict):
                        try:
                            eval_score = float(metrics.get("eval_score", 0.0))
                        except (TypeError, ValueError):
                            eval_score = 0.0
                        if not math.isfinite(eval_score):
                            eval_score = 0.0
                    adapter_id = self.register_adapter(
                        name=f"adapter-{job_id[:8]}",
                        base_model=job["base_model"],
                        project=job["project"],
                        description=f"Adapter reported by job {job_id}",
                        stored_path=artifact_path,
                        eval_score=eval_score,
                    )["id"]
                    registered_here = True
            with self.store.session() as conn:
                updated = conn.execute(
                    "UPDATE finetune_jobs SET status=?, progress=?, output_adapter_id=?, "
                    "error_message=?, completed_at=?, updated_at=? WHERE id=? AND status IN ('queued','running')",
                    (
                        status,
                        1.0 if not error else 0.0,
                        adapter_id,
                        error,
                        now,
                        now,
                        job_id,
                    ),
                )
                if updated.rowcount != 1 and registered_here:
                    conn.execute(
                        "DELETE FROM lora_adapters WHERE id=? AND active=0",
                        (adapter_id,),
                    )
        if updated.rowcount != 1:
            # A cancellation request wins against late worker completion.
            return self.get_job(job_id)
        return self.get_job(job_id)

    # ------------------------------------------------------------------
    # LoRA adapters
    # ------------------------------------------------------------------

    def register_adapter(
        self,
        name: str,
        base_model: str,
        *,
        project: str = "default",
        description: str = "",
        rank: int = 16,
        alpha: float = 16.0,
        target_modules: list[str] | None = None,
        stored_path: str = "",
        size_bytes: int = 0,
        eval_score: float = 0.0,
    ) -> dict[str, Any]:
        if not name.strip():
            raise ValueError("Adapter name is required.")
        now = utc_now()
        adapter_id = unique_id("lora", project, name, base_model)
        with self.store.session() as conn:
            conn.execute(
                "INSERT INTO lora_adapters VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    adapter_id,
                    project,
                    name.strip(),
                    base_model,
                    description,
                    rank,
                    alpha,
                    json.dumps(target_modules or ["q_proj", "v_proj"]),
                    stored_path,
                    size_bytes,
                    0,
                    eval_score,
                    1,
                    "{}",
                    now,
                    now,
                ),
            )
        return self.get_adapter(adapter_id)

    def get_adapter(self, adapter_id: str) -> dict[str, Any]:
        with self.store.session() as conn:
            row = conn.execute(
                "SELECT id,project,name,base_model,description,rank,alpha,"
                "target_modules_json,stored_path,size_bytes,active,eval_score,"
                "version,metadata_json,created_at,updated_at "
                "FROM lora_adapters WHERE id=?",
                (adapter_id,),
            ).fetchone()
        if not row:
            raise KeyError(f"Adapter not found: {adapter_id}")
        return {
            "id": row[0],
            "project": row[1],
            "name": row[2],
            "base_model": row[3],
            "description": row[4],
            "rank": row[5],
            "alpha": row[6],
            "target_modules": json.loads(row[7] or "[]"),
            "stored_path": row[8],
            "size_bytes": row[9],
            "active": bool(row[10]),
            "eval_score": row[11],
            "version": row[12],
            "metadata": json.loads(row[13] or "{}"),
            "created_at": row[14],
            "updated_at": row[15],
        }

    def list_adapters(
        self, *, project: str = "default", base_model: str = ""
    ) -> list[dict[str, Any]]:
        query = "SELECT id FROM lora_adapters WHERE project=?"
        params: list[Any] = [project]
        if base_model:
            query += " AND base_model=?"
            params.append(base_model)
        query += " ORDER BY eval_score DESC, created_at DESC"
        with self.store.session() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self.get_adapter(r[0]) for r in rows]

    def activate_adapter(
        self, adapter_id: str, *, project: str = "default"
    ) -> dict[str, Any]:
        """Activate an adapter (deactivates others for the same base model)."""
        adapter = self.get_adapter(adapter_id)
        # Looked up by id alone, another project's adapter would be switched on
        # here while this project's own adapters were switched off.
        if adapter["project"] != project:
            raise KeyError(f"Adapter not found: {adapter_id}")
        now = utc_now()
        with self.store.session() as conn:
            # Deactivate all adapters for same base model in project
            conn.execute(
                "UPDATE lora_adapters SET active=0, updated_at=? "
                "WHERE project=? AND base_model=?",
                (now, project, adapter["base_model"]),
            )
            # Activate this one
            conn.execute(
                "UPDATE lora_adapters SET active=1, updated_at=? WHERE id=?",
                (now, adapter_id),
            )
        return self.get_adapter(adapter_id)

    # ------------------------------------------------------------------
    # Templates
    # ------------------------------------------------------------------

    def list_templates(self) -> list[dict[str, Any]]:
        with self.store.session() as conn:
            rows = conn.execute(
                "SELECT id,name,description,method,config_json,use_case,created_at "
                "FROM finetune_templates ORDER BY name"
            ).fetchall()
        return [
            {
                "id": r[0],
                "name": r[1],
                "description": r[2],
                "method": r[3],
                "config": json.loads(r[4] or "{}"),
                "use_case": r[5],
                "created_at": r[6],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self, *, project: str = "default") -> dict[str, Any]:
        with self.store.session() as conn:
            n_datasets = conn.execute(
                "SELECT COUNT(*) FROM finetune_datasets WHERE project=?", (project,)
            ).fetchone()[0]
            n_jobs = conn.execute(
                "SELECT COUNT(*) FROM finetune_jobs WHERE project=?", (project,)
            ).fetchone()[0]
            n_adapters = conn.execute(
                "SELECT COUNT(*) FROM lora_adapters WHERE project=?", (project,)
            ).fetchone()[0]
            job_statuses = conn.execute(
                "SELECT status, COUNT(*) FROM finetune_jobs WHERE project=? GROUP BY status",
                (project,),
            ).fetchall()
        return {
            "datasets": n_datasets,
            "jobs": n_jobs,
            "adapters": n_adapters,
            "job_statuses": dict(job_statuses),
            "project": project,
            "cpu_training": {
                "torch_installed": importlib.util.find_spec("torch") is not None,
                "algorithm": "approximate-layer-proxy-lora",
                "requires_local_model": True,
            },
            "features": [
                "lora",
                "qlora",
                "full-finetune",
                "dataset-curation",
                "train-val-split",
                "jsonl-export",
                "adapter-versioning",
                "adapter-activation",
                "eval-scoring",
                "config-templates",
            ],
        }

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def add_checkpoint(
        self,
        job_id: str,
        *,
        project: str = "default",
        step: int = 0,
        epoch: float = 0.0,
        train_loss: float = 0.0,
        val_loss: float = 0.0,
        metrics: dict[str, Any] | None = None,
        adapter_path: str = "",
    ) -> dict[str, Any]:
        """Record a checkpoint emitted during training."""
        job_id = str(job_id).strip()
        project = str(project).strip() or "default"
        if not job_id:
            raise ValueError("job_id is required.")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        checkpoint_id = sha256_hex(f"{job_id}:{step}:{now}")[:24]
        with self.store.session() as conn:
            row = conn.execute(
                "SELECT id FROM finetune_jobs WHERE id = ? AND project = ?",
                (job_id, project),
            ).fetchone()
            if not row:
                raise KeyError("Fine-tuning job not found.")
            conn.execute(
                """INSERT OR REPLACE INTO finetune_checkpoints
                   (id, job_id, project, step, epoch, train_loss, val_loss,
                    metrics_json, adapter_path, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    checkpoint_id,
                    job_id,
                    project,
                    step,
                    epoch,
                    train_loss,
                    val_loss,
                    json.dumps(metrics or {}),
                    str(adapter_path).strip(),
                    now,
                ),
            )
        return self.get_checkpoint(checkpoint_id, project=project)

    def get_checkpoint(
        self, checkpoint_id: str, *, project: str = "default"
    ) -> dict[str, Any]:
        checkpoint_id = str(checkpoint_id).strip()
        project = str(project).strip() or "default"
        with self.store.session() as conn:
            row = conn.execute(
                "SELECT * FROM finetune_checkpoints WHERE id = ? AND project = ?",
                (checkpoint_id, project),
            ).fetchone()
        if not row:
            raise KeyError("Checkpoint not found.")
        return _checkpoint_row(row)

    def list_checkpoints(
        self, *, project: str = "default", job_id: str = "", limit: int = 50
    ) -> list[dict[str, Any]]:
        project = str(project).strip() or "default"
        clauses = ["project = ?"]
        params: list[Any] = [project]
        if job_id:
            clauses.append("job_id = ?")
            params.append(job_id)
        params.append(max(1, min(limit, 200)))
        with self.store.session() as conn:
            rows = conn.execute(
                f"SELECT * FROM finetune_checkpoints WHERE {' AND '.join(clauses)} ORDER BY step ASC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [_checkpoint_row(r) for r in rows]

    # ------------------------------------------------------------------
    # CPU streaming fine-tune
    # ------------------------------------------------------------------

    def _validate_model_dir(self, model_dir: str) -> Path:
        return resolve_model_dir(model_dir)

    def run_job_cpu_streaming(
        self,
        job_id: str,
        model_dir: str,
        *,
        project: str = "default",
        output_dir: str = "",
    ) -> dict[str, Any]:
        """Launch CPU streaming fine-tune for job_id in a background thread.

        Loads the dataset examples from the job's dataset, then calls the
        streaming engine.  Progress is written back via update_job_progress and
        add_checkpoint so the frontend can poll /api/finetune/jobs/{id}.

        Returns immediately with ``{"started": True, "job_id": job_id}``.
        The job status transitions: queued → running → completed|failed.
        """
        job = self.get_job(job_id, project=project)
        if job["status"] != "queued":
            raise RuntimeError(
                f"Job {job_id} is not in a runnable state: {job['status']}"
            )

        dataset_id = job["dataset_id"]
        config = job.get("config") or {}
        if isinstance(config, str):
            config = json.loads(config or "{}")
        validate_job_config(config)
        model_dir = str(self._validate_model_dir(model_dir))

        with self.store.session() as conn:
            rows = conn.execute(
                "SELECT user_input, assistant_output, system_prompt "
                "FROM finetune_examples WHERE dataset_id = ? AND project = ? AND split = 'train' LIMIT 10000",
                (dataset_id, project),
            ).fetchall()

        examples = [
            {
                "input": (r["user_input"] or ""),
                "output": (r["assistant_output"] or ""),
            }
            for r in rows
        ]

        if not output_dir:
            output_dir = str(Path(self.store.data_dir) / "finetune_adapters" / job_id)
        output_dir = str(resolve_output_dir(self.store.data_dir, output_dir))

        def _progress(progress: float, loss: float, msg: str) -> None:
            try:
                self.update_job_progress(job_id, progress, loss=loss, status="running")
            except Exception:
                pass

        def _checkpoint(
            epoch: int, step: int, adapter_path: str, train_loss: float
        ) -> None:
            # A checkpoint is not complete until its manifest is persisted.
            self.add_checkpoint(
                job_id,
                project=project,
                step=step,
                epoch=float(epoch),
                train_loss=train_loss,
                adapter_path=adapter_path,
            )

        def _run() -> None:
            now = utc_now()
            with self._job_transition_lock, self.store.session() as conn:
                claimed = conn.execute(
                    "UPDATE finetune_jobs SET status='running', started_at=CASE "
                    "WHEN started_at='' THEN ? ELSE started_at END, updated_at=? "
                    "WHERE id=? AND project=? AND status='queued'",
                    (now, now, job_id, project),
                )
            if claimed.rowcount != 1:
                # It may have been cancelled after the HTTP request returned
                # but before this worker acquired its claim.
                self._finish_job_cancelled(job_id, project)
                return
            try:
                self.update_job_progress(job_id, 0.0, loss=0.0, status="running")
                result = run_cpu_finetune(
                    model_dir=model_dir,
                    dataset_examples=examples,
                    output_dir=output_dir,
                    rank=int(config.get("rank", 16)),
                    alpha=float(config.get("alpha", 32.0)),
                    lr=float(config.get("lr", 2e-4)),
                    epochs=int(config.get("epochs", 3)),
                    accumulation_steps=int(config.get("accumulation_steps", 4)),
                    max_seq_len=int(config.get("max_seq_len", 512)),
                    progress_callback=_progress,
                    checkpoint_callback=_checkpoint,
                    cancel_check=lambda: self._job_cancel_requested(job_id, project),
                )
                if self._job_cancel_requested(job_id, project):
                    raise TrainingCancelled("Fine-tuning cancellation requested.")
                adapter_id = ""
                with self._job_transition_lock:
                    if self._job_cancel_requested(job_id, project):
                        raise TrainingCancelled("Fine-tuning cancellation requested.")
                    adapter_id = self.register_adapter(
                        name=f"adapter-{job_id[:8]}",
                        base_model=job["base_model"],
                        project=project,
                        description=f"CPU streaming LoRA from job {job_id}",
                        rank=int(config.get("rank", 16)),
                        alpha=float(config.get("alpha", 32.0)),
                        stored_path=result["adapter_path"],
                        size_bytes=_file_size(result["adapter_path"]),
                    )["id"]
                    completed = self.complete_job(job_id, adapter_id=adapter_id)
                    if completed["status"] == "cancelling":
                        if adapter_id:
                            with self.store.session() as conn:
                                conn.execute(
                                    "DELETE FROM lora_adapters WHERE id=? AND project=? AND active=0",
                                    (adapter_id, project),
                                )
                        self._finish_job_cancelled(job_id, project)
            except TrainingCancelled:
                self._finish_job_cancelled(job_id, project)
            except Exception as exc:
                try:
                    if self._job_cancel_requested(job_id, project):
                        self._finish_job_cancelled(job_id, project)
                    else:
                        self.complete_job(job_id, error=str(exc))
                except Exception:
                    pass

        t = threading.Thread(
            target=carry_account(_run), daemon=True, name=f"cpu-finetune-{job_id[:8]}"
        )
        t.start()
        return {"started": True, "job_id": job_id}

    def start_model_training(
        self,
        job_id: str,
        *,
        project: str = "default",
        output_dir: str = "",
        checkpoint_interval: int = 10,
    ) -> dict[str, Any]:
        """Start actual model training for a fine-tuning job.

        This is a simplified interface to run_job_cpu_streaming that provides
        reasonable defaults for training. It will:
        1. Load the job and its dataset
        2. Start CPU-based fine-tuning in background
        3. Create checkpoints at specified intervals
        4. Track progress and training metrics

        Returns immediately with training status.

        Note: Genuine training requires:
        - Compatible local model files (tokenizer, config) in model_dir
        - Sufficient system resources for training process
        - Proper torch/transformers installation for the selected model architecture

        The training runs in a background thread with periodic checkpointing.
        Actual model quality depends on dataset size, training duration, and model fit.
        This implementation supports LoRA-based adaptation for smaller models.
        """
        job = self.get_job(job_id, project=project)

        if job["status"] != "queued":
            raise RuntimeError(
                f"Job {job_id} is not in a runnable state: {job['status']}"
            )

        # Get the model directory from job config or use default
        config = job.get("config") or {}
        if isinstance(config, str):
            config = json.loads(config or "{}")

        model_dir = str(config.get("model_dir") or config.get("base_model", ""))
        if not model_dir:
            raise ValueError("model_dir or base_model is required in job config")

        # Use default output directory if not specified
        if not output_dir:
            output_dir = str(Path(self.store.data_dir) / "finetune_models" / job_id)

        # Store checkpoint interval in job config
        config["checkpoint_interval"] = checkpoint_interval

        try:
            self.run_job_cpu_streaming(
                job_id,
                model_dir,
                project=project,
                output_dir=output_dir,
            )
            return {
                "started": True,
                "job_id": job_id,
                "status": "running",
                "output_dir": output_dir,
                "checkpoint_interval": checkpoint_interval,
                "message": f"Training started for job {job_id}",
            }
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Failed to start training: {exc}") from exc


_CONFIG_INT_BOUNDS = {
    "rank": (1, 256),
    "epochs": (1, 1000),
    "max_seq_len": (1, 131072),
    "accumulation_steps": (1, 4096),
}


def validate_job_config(config: dict[str, Any]) -> None:
    """Reject out-of-range user job settings with a clear ValueError."""
    for key, (low, high) in _CONFIG_INT_BOUNDS.items():
        if key not in config:
            continue
        raw = config[key]
        try:
            if isinstance(raw, bool) or (
                isinstance(raw, float) and not raw.is_integer()
            ):
                raise ValueError
            value = int(raw)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                f"{key} must be an integer between {low} and {high}."
            ) from None
        if not low <= value <= high:
            raise ValueError(f"{key} must be between {low} and {high} (got {value}).")
    for key in ("alpha", "lr"):
        if key in config:
            try:
                value = float(config[key])
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{key} must be a positive number.") from None
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be a positive finite number.")


def resolve_output_dir(data_dir: str | Path, output_dir: str | Path) -> Path:
    """Resolve ``output_dir`` and require it to live inside ``data_dir``.

    Resolution follows symlinks, so a link that points outside the data
    directory is rejected the same way as a ``..`` escape.
    """
    root = Path(data_dir).resolve()
    try:
        candidate = Path(output_dir).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError):
        raise ValueError(
            "output_dir must be inside the OpenAgent data directory."
        ) from None
    return resolved


def resolve_model_dir(model_dir: str | Path) -> Path:
    """Require an existing local directory that passes NVMe storage admission."""
    try:
        resolved = Path(model_dir).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        raise ValueError("model_dir must be an existing local directory.") from None
    if not resolved.is_dir():
        raise ValueError("model_dir must be an existing local directory.")
    require_nvme_path(resolved)  # raises NVMeStorageError (a ValueError)
    return resolved


def _file_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _checkpoint_row(row: Any) -> dict[str, Any]:
    try:
        metrics = json.loads(row["metrics_json"] or "{}")
    except (TypeError, ValueError):
        metrics = {}
    return {
        "id": str(row["id"]),
        "job_id": str(row["job_id"]),
        "project": str(row["project"]),
        "step": int(row["step"]),
        "epoch": float(row["epoch"]),
        "train_loss": float(row["train_loss"]),
        "val_loss": float(row["val_loss"]),
        "metrics": metrics,
        "adapter_path": str(row["adapter_path"] or ""),
        "created_at": str(row["created_at"]),
    }
