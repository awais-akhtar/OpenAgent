"""Conversation service backed by local memory and the model gateway."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any, Iterator

from openagent.domain.assistant.context import ContextEngine
from openagent.domain.media.media import MediaManager
from openagent.infrastructure.persistence.models import AuditEvent, ChatMessage
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.hashing import sha256_hex
from openagent.model_gateway import ModelGateway, ModelResult, ProviderUnavailableError

from .conversation_history import ConversationHistory, _context_project


class ChatService(ConversationHistory):
    def __init__(self, store: OpenAgentStore, gateway: ModelGateway | None = None):
        self.store = store
        self.context = ContextEngine(store)
        self.gateway = gateway or ModelGateway()
        self.media = MediaManager(store)
        self.initialize()

    def initialize(self) -> None:
        with self.store.session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversation_branches (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    source_conversation_id TEXT NOT NULL,
                    branch_conversation_id TEXT NOT NULL,
                    at_message_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversation_branches_project
                    ON conversation_branches(project, created_at DESC);

                CREATE TABLE IF NOT EXISTS conversation_replays (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    replay_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def send(
        self,
        content: str,
        *,
        conversation_id: str | None = None,
        project: str = "default",
        provider: str = "local",
        model: str | None = None,
        allow_external: bool = False,
        attachments: list[dict[str, Any]] | None = None,
        owner: str = "",
        cancelled=None,
        temperature: float | None = None,
        seed: int | None = None,
        stop_token_ids=None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_strings=None,
        max_output_tokens: int | None = None,
    ) -> dict[str, object]:
        if max_output_tokens is not None and (
            type(max_output_tokens) is not int or max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")
        if cancelled is not None and not callable(cancelled):
            raise ValueError("chat cancellation must be callable")
        if cancelled is not None and cancelled():
            raise InterruptedError("chat request cancelled before persistence")
        # Provider names and the local/external boundary are request
        # validation, not generation failures. Resolve them before writing a
        # conversation turn so a rejected provider cannot leave a dangling
        # user message behind.
        selected_provider = self.gateway.select_provider(
            provider, allow_external=allow_external
        )
        controls = self.gateway.validate_generation_options(
            provider=selected_provider,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
            stop_strings=stop_strings,
        )
        temperature, seed, stop_token_ids, top_p, top_k, stop_strings = (
            controls["temperature"],
            controls["seed"],
            controls["stop_token_ids"],
            controls["top_p"],
            controls["top_k"],
            controls["stop_strings"],
        )
        attachments = self._resolve_attachments(
            attachments, project=project, owner=owner
        )
        if cancelled is not None and cancelled():
            raise InterruptedError("chat request cancelled before persistence")
        conversation, user_message = self._record_user_message(
            content,
            conversation_id=conversation_id,
            project=project,
            attachments=attachments,
            owner=owner,
        )
        messages = self._build_model_messages(
            conversation["id"],
            project,
            query=content,
            attachments=attachments,
            owner=owner,
        )
        effective_attachments = attachments or self._historical_attachments(
            self.store.list_chat_messages(
                str(conversation["id"]), project=project, owner=owner, limit=5000
            ),
            None,
            project=project,
            owner=owner,
        )
        result = self._complete_with_attachments(
            messages,
            attachments=effective_attachments,
            provider=provider,
            model=model,
            allow_external=allow_external,
            project=project,
            owner=owner,
            cancelled=cancelled,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
            stop_strings=stop_strings,
            max_output_tokens=max_output_tokens,
        )
        if cancelled is not None and cancelled():
            raise InterruptedError(
                "chat request cancelled before assistant persistence"
            )
        assistant_message = self._record_assistant_message(
            conversation,
            result.content,
            provider=result.provider,
            model=result.model,
            metadata=result.metadata,
            project=project,
            owner=owner,
        )
        return {
            "conversation": conversation,
            "conversation_id": conversation["id"],
            "messages": [user_message, assistant_message],
            "provider": result.provider,
            "model": result.model,
            "runtime_profile": result.metadata.get("smooth_runtime", {}),
            "routing": {
                "fallback_from": result.metadata.get("fallback_from", ""),
                "smooth_options": result.metadata.get("smooth_options", {}),
            },
        }

    def stream(
        self,
        content: str,
        *,
        conversation_id: str | None = None,
        project: str = "default",
        provider: str = "local",
        model: str | None = None,
        allow_external: bool = False,
        attachments: list[dict[str, Any]] | None = None,
        cancelled=None,
        owner: str = "",
        temperature: float | None = None,
        seed: int | None = None,
        stop_token_ids=None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_strings=None,
        max_output_tokens: int | None = None,
    ) -> Iterator[dict[str, object]]:
        from openagent.adaptive_engine.execution_service import ExecutionCancelled

        if max_output_tokens is not None and (
            type(max_output_tokens) is not int or max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")
        if cancelled is not None and not callable(cancelled):
            raise ValueError("stream cancellation must be callable")

        def check_cancelled() -> None:
            if cancelled is not None and cancelled():
                raise ExecutionCancelled("chat stream request cancelled")

        # This generator is lazy: callers can obtain it before any body runs.
        # Keep provider validation ahead of the first event and, critically,
        # ahead of persisting the user's message.
        check_cancelled()
        selected_provider = self.gateway.select_provider(
            provider, allow_external=allow_external
        )
        controls = self.gateway.validate_generation_options(
            provider=selected_provider,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
            stop_strings=stop_strings,
        )
        temperature, seed, stop_token_ids, top_p, top_k, stop_strings = (
            controls["temperature"],
            controls["seed"],
            controls["stop_token_ids"],
            controls["top_p"],
            controls["top_k"],
            controls["stop_strings"],
        )
        attachments = self._resolve_attachments(
            attachments, project=project, owner=owner
        )
        check_cancelled()
        conversation, user_message = self._record_user_message(
            content,
            conversation_id=conversation_id,
            project=project,
            attachments=attachments,
            owner=owner,
        )
        yield {
            "type": "conversation",
            "conversation": conversation,
            "message": user_message,
        }
        yield {
            "type": "status",
            "status": "started",
            "provider": provider,
            "model": model or "",
            "conversation_id": conversation["id"],
        }

        check_cancelled()
        messages = self._build_model_messages(
            conversation["id"],
            project,
            query=content,
            attachments=attachments,
            owner=owner,
        )
        effective_attachments = attachments or self._historical_attachments(
            self.store.list_chat_messages(
                str(conversation["id"]), project=project, owner=owner, limit=5000
            ),
            None,
            project=project,
            owner=owner,
        )
        attachment_context = self._attachment_context(
            effective_attachments, project=project, owner=owner
        )
        vision = self._vision_attachment(
            effective_attachments, project=project, owner=owner, cancelled=cancelled
        )
        if attachment_context and vision is None:
            check_cancelled()
            result = self._complete_with_attachments(
                messages,
                attachments=effective_attachments,
                provider=provider,
                model=model,
                allow_external=allow_external,
                cancelled=cancelled,
                project=project,
                owner=owner,
                temperature=temperature,
                seed=seed,
                stop_token_ids=stop_token_ids,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
                max_output_tokens=max_output_tokens,
            )
            check_cancelled()
            yield {
                "type": "chunk",
                "provider": result.provider,
                "model": result.model,
                "content": result.content,
                "done": False,
                "metadata": result.metadata,
            }
            check_cancelled()
            assistant_message = self._record_assistant_message(
                conversation,
                result.content,
                provider=result.provider,
                model=result.model,
                metadata=result.metadata,
                project=project,
                owner=owner,
            )
            yield {"type": "message", "message": assistant_message, "done": True}
            return

        parts: list[str] = []
        chunk_provider = provider
        chunk_model = model or ""
        chunk_metadata = {}
        if vision is not None:
            image, media_type = vision
            response = self.gateway.stream_complete_vision(
                messages,
                image,
                media_type=media_type,
                provider_id=provider,
                model=model,
                allow_external=allow_external,
                cancelled=cancelled,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                seed=seed,
                stop_token_ids=stop_token_ids,
                top_p=top_p,
                top_k=top_k,
            )
        else:
            response = self.gateway.stream_complete(
                messages,
                provider_id=provider,
                model=model,
                allow_external=allow_external,
                cancelled=cancelled,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                seed=seed,
                stop_token_ids=stop_token_ids,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
            )
        try:
            for chunk in response:
                check_cancelled()
                if chunk.content:
                    parts.append(chunk.content)
                chunk_provider = chunk.provider
                chunk_model = chunk.model
                chunk_metadata = chunk.metadata
                yield {
                    "type": "chunk",
                    "provider": chunk.provider,
                    "model": chunk.model,
                    "content": chunk.content,
                    "done": False,
                    "metadata": chunk.metadata,
                }
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                # A provider iterator's close hook is best-effort cleanup when
                # iteration already failed or the caller closed this generator.
                # Do not replace that primary failure with a secondary teardown
                # error; when the stream otherwise completed, surface cleanup
                # failure so the caller does not mistake it for a clean finish.
                primary_error = sys.exc_info()[1]
                try:
                    close()
                except BaseException as cleanup_error:
                    if primary_error is None:
                        raise
                    try:
                        primary_error.add_note(
                            "chat provider stream cleanup failed: "
                            + type(cleanup_error).__name__
                        )
                    except BaseException:
                        pass

        check_cancelled()
        assistant_message = self._record_assistant_message(
            conversation,
            "".join(parts),
            provider=chunk_provider,
            model=chunk_model,
            metadata=chunk_metadata,
            project=project,
            owner=owner,
        )
        yield {"type": "message", "message": assistant_message, "done": True}

    def _record_user_message(
        self,
        content: str,
        *,
        conversation_id: str | None,
        project: str,
        attachments: list[dict[str, Any]] | None = None,
        owner: str = "local",
    ) -> tuple[dict[str, object], dict[str, object]]:
        content = content.strip()
        if not content:
            raise ValueError("Message content is required.")
        conversation = self.store.ensure_conversation(
            conversation_id,
            title=content[:80],
            project=project,
            owner=owner,
        )
        user_message = self.store.add_chat_message(
            ChatMessage(
                conversation_id=str(conversation["id"]),
                role="user",
                content=content,
                provider="user",
                model="human",
                metadata={"attachments": self._attachment_records(attachments)},
            ),
            project=project,
            owner=owner,
        )
        self.context.ingest(
            title=f"User message: {conversation['title']}",
            content=content,
            type="conversation",
            source="chat",
            project=_context_project(project, owner),
            metadata={
                "conversation_id": conversation["id"],
                "role": "user",
                "owner": owner or "local",
            },
        )
        return conversation, user_message

    def _record_assistant_message(
        self,
        conversation: dict[str, object],
        content: str,
        *,
        provider: str,
        model: str,
        metadata: dict[str, object],
        project: str,
        owner: str = "local",
    ) -> dict[str, object]:
        assistant_message = self.store.add_chat_message(
            ChatMessage(
                conversation_id=str(conversation["id"]),
                role="assistant",
                content=content,
                provider=provider,
                model=model,
                metadata=metadata,
            ),
            project=project,
            owner=owner,
        )
        self.context.ingest(
            title=f"Assistant response: {conversation['title']}",
            content=content,
            type="conversation",
            source=f"model:{provider}",
            project=_context_project(project, owner),
            metadata={
                "conversation_id": conversation["id"],
                "role": "assistant",
                "owner": owner or "local",
            },
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="chat",
                action="model.complete",
                resource=f"conversation:{conversation['id']}",
                project=_context_project(project, owner),
                status="allowed",
                metadata={"provider": provider, "model": model, **metadata},
            )
        )
        return assistant_message

    def record_research(
        self,
        query: str,
        report: str,
        *,
        conversation_id: str | None = None,
        project: str = "default",
        sources: list[dict[str, object]] | None = None,
        research_session_id: str = "",
        owner: str = "local",
    ) -> dict[str, object]:
        """Persist a completed research exchange in ordinary chat history."""

        conversation, user_message = self._record_user_message(
            query,
            conversation_id=conversation_id,
            project=project,
            owner=owner,
        )
        source_records = sources or []
        assistant_message = self._record_assistant_message(
            conversation,
            report,
            provider="research",
            model="source-backed-research",
            metadata={
                "research_session_id": research_session_id,
                "source_count": len(source_records),
                "sources": source_records[:20],
            },
            project=project,
            owner=owner,
        )
        return {
            "conversation": conversation,
            "conversation_id": conversation["id"],
            "messages": [user_message, assistant_message],
        }

    def _build_model_messages(
        self,
        conversation_id: str,
        project: str,
        *,
        query: str = "",
        attachments: list[dict[str, Any]] | None = None,
        owner: str = "",
    ) -> list[dict[str, str]]:
        context_project = _context_project(project, owner)
        snapshot = self.context.snapshot(project=context_project, limit=40)
        terms = (
            ", ".join(item["term"] for item in snapshot["top_terms"][:8]) or "none yet"
        )
        history = self.store.list_chat_messages(
            conversation_id, project=project, owner=owner, limit=5000
        )
        attachment_text = self._attachment_context(
            attachments, project=project, owner=owner
        )
        historical_attachments = self._historical_attachments(
            history,
            attachments,
            project=project,
            owner=owner,
        )
        historical_attachment_text = self._attachment_context(
            historical_attachments,
            project=project,
            owner=owner,
        )
        has_file_evidence = bool(attachment_text or historical_attachment_text)
        evidence = (
            self.context.search(query, project=context_project, limit=6)
            if query.strip() and not has_file_evidence
            else []
        )
        evidence_text = "\n".join(
            f"- {item.get('title') or item.get('type') or 'Local source'}: {str(item.get('content', ''))[:700]}"
            for item in evidence
            if str(item.get("content", "")).strip()
        )
        system = (
            "You are OpenAgent, a self-hosted privacy-first AI operating system. "
            "Respect local-first boundaries. "
            f"Project: {project}. Memory events: {snapshot['event_count']}. Top terms: {terms}. "
            "Use retrieved local evidence when it is relevant, but never pretend it is current web research. "
            "Infer the user's intent when spelling or grammar is imperfect and ask only when ambiguity changes the answer."
        )
        if evidence_text:
            system += (
                f"\n\nRetrieved local knowledge for this request:\n{evidence_text}"
            )
        if attachment_text:
            system += (
                "\n\nFiles attached to the current message were processed locally. Their evidence is included in the current user turn. "
                "Read it and answer from it; never claim that attachments are unavailable. State a limitation only when "
                "the supplied extraction is genuinely insufficient."
            )
        elif historical_attachment_text:
            system += (
                "\n\nFiles from earlier turns in this conversation remain available locally. Use the relevant file "
                "when the user refers to 'this file', its filename, or asks a follow-up about its contents. The selected "
                "file evidence is included in the current user turn."
            )
        project_memory = self._project_conversation_memory(
            project=context_project,
            current_conversation_id=conversation_id,
            current_query=query,
        )
        if project_memory:
            system += (
                "\n\nRecent memory from this project and other conversations follows. "
                "Use it to resolve follow-up references and stable user preferences; ignore unrelated items.\n"
                + project_memory
            )
        recent_history = history[-100:]
        earlier_memory = self._select_conversation_memory(
            history[:-100], query=query, limit=48
        )
        if earlier_memory:
            system += (
                "\n\nDurable memory selected from earlier turns in this conversation. These turns remain stored even "
                "after the app is closed; use them when they answer a follow-up.\n"
                + earlier_memory
            )
        messages = [{"role": "system", "content": system}]
        turn_attachment_text = attachment_text or historical_attachment_text
        for item in recent_history:
            if item["role"] not in {"user", "assistant", "system"}:
                continue
            content = str(item["content"])
            if (
                turn_attachment_text
                and item is recent_history[-1]
                and item["role"] == "user"
            ):
                content += (
                    "\n\n<attached_evidence>\n"
                    + turn_attachment_text
                    + "\n</attached_evidence>"
                )
            messages.append({"role": item["role"], "content": content})
        return messages

    def _complete_with_attachments(
        self,
        messages: list[dict[str, str]],
        *,
        attachments: list[dict[str, Any]] | None,
        provider: str,
        model: str | None,
        allow_external: bool,
        cancelled=None,
        project: str = "default",
        owner: str = "",
        temperature: float | None = None,
        seed: int | None = None,
        stop_token_ids=None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_strings=None,
        max_output_tokens: int | None = None,
    ) -> ModelResult:
        vision = self._vision_attachment(
            attachments, project=project, owner=owner, cancelled=cancelled
        )
        attachment_context = self._attachment_context(
            attachments, project=project, owner=owner
        )
        if vision is not None:
            image, media_type = vision
            try:
                result = self.gateway.complete_vision(
                    messages,
                    image,
                    media_type=media_type,
                    provider_id=provider,
                    model=model,
                    allow_external=allow_external,
                    cancelled=cancelled,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                    seed=seed,
                    stop_token_ids=stop_token_ids,
                    top_p=top_p,
                    top_k=top_k,
                )
                if attachment_context and _denies_attachment_access(result.content):
                    return self.gateway.complete_vision(
                        self._attachment_correction(messages),
                        image,
                        media_type=media_type,
                        provider_id=provider,
                        model=model,
                        allow_external=allow_external,
                        cancelled=cancelled,
                        max_output_tokens=max_output_tokens,
                        temperature=temperature,
                        seed=seed,
                        stop_token_ids=stop_token_ids,
                        top_p=top_p,
                        top_k=top_k,
                    )
                return result
            except ProviderUnavailableError:
                if not attachment_context:
                    raise
                messages = [
                    *messages,
                    {
                        "role": "system",
                        "content": "Native image understanding was unavailable for this turn. Use the locally extracted "
                        "image metadata already supplied and explain the limitation briefly.",
                    },
                ]
        completion_options = {
            "provider_id": provider,
            "model": model,
            "allow_external": allow_external,
        }
        if cancelled is not None:
            completion_options["cancelled"] = cancelled
        if temperature is not None:
            completion_options["temperature"] = temperature
        if seed is not None:
            completion_options["seed"] = seed
        if stop_token_ids is not None:
            completion_options["stop_token_ids"] = stop_token_ids
        if top_p is not None:
            completion_options["top_p"] = top_p
        if top_k is not None:
            completion_options["top_k"] = top_k
        if stop_strings:
            completion_options["stop_strings"] = stop_strings
        if max_output_tokens is not None:
            completion_options["max_output_tokens"] = max_output_tokens
        result = self.gateway.complete(messages, **completion_options)
        if attachment_context and _denies_attachment_access(result.content):
            if cancelled is not None and cancelled():
                from openagent.adaptive_engine.execution_service import (
                    ExecutionCancelled,
                )

                raise ExecutionCancelled("chat stream request cancelled")
            return self.gateway.complete(
                self._attachment_correction(messages),
                provider_id=provider,
                model=model,
                allow_external=allow_external,
                **({"cancelled": cancelled} if cancelled is not None else {}),
                **({"temperature": temperature} if temperature is not None else {}),
                **({"seed": seed} if seed is not None else {}),
                **(
                    {"stop_token_ids": stop_token_ids}
                    if stop_token_ids is not None
                    else {}
                ),
                **({"top_p": top_p} if top_p is not None else {}),
                **({"top_k": top_k} if top_k is not None else {}),
                **({"stop_strings": stop_strings} if stop_strings else {}),
                **(
                    {"max_output_tokens": max_output_tokens}
                    if max_output_tokens is not None
                    else {}
                ),
            )
        return result

    @staticmethod
    def _attachment_correction(messages: list[dict[str, str]]) -> list[dict[str, str]]:
        return [
            *messages,
            {
                "role": "system",
                "content": "Correction: the attachment was already processed and its readable contents are inside the "
                "current user message under <attached_evidence>. Answer directly from that evidence. Do not say that you "
                "cannot access or process the attachment, and do not ask the user to paste text that is already present.",
            },
        ]

    def _vision_attachment(
        self,
        attachments: list[dict[str, Any]] | None,
        *,
        project: str = "default",
        owner: str = "",
        cancelled=None,
    ) -> tuple[bytes, str] | None:
        if cancelled is not None and not callable(cancelled):
            raise ValueError("vision cancellation must be callable")
        if cancelled is not None and cancelled():
            raise InterruptedError("vision attachment loading cancelled")
        self._validate_vision_attachment_count(attachments)
        image_items = [
            item
            for item in attachments or []
            if isinstance(item, dict) and item.get("media_type") == "image"
        ]
        for item in image_items:
            asset_id = str(item.get("id") or item.get("asset_id") or "").strip()
            asset = (
                self._owned_asset(asset_id, project=project, owner=owner)
                if asset_id
                else None
            )
            stored_path = str((asset or {}).get("stored_path", ""))
            path = Path(stored_path) if stored_path else None
            if path and path.is_file():
                maximum = 256 * 1024**2
                with path.open("rb") as source:
                    before = os.fstat(source.fileno())
                    if (
                        not stat.S_ISREG(before.st_mode)
                        or not 0 < before.st_size <= maximum
                    ):
                        raise ValueError(
                            "Image attachment must be a non-empty regular file within 256 MiB."
                        )
                    data = source.read(before.st_size + 1)
                    after = os.fstat(source.fileno())
                if cancelled is not None and cancelled():
                    raise InterruptedError("vision attachment loading cancelled")
                current = path.stat()

                def stamp(info):
                    return (
                        info.st_dev,
                        info.st_ino,
                        info.st_size,
                        info.st_mtime_ns,
                        info.st_ctime_ns,
                    )

                def content_identity(info):
                    # Windows can report a small ctime discrepancy between a
                    # still-open handle and a path lookup even when the file
                    # identity/content is unchanged. The asset's stored hash
                    # below is the content authority; retain identity, size,
                    # and mtime checks here without treating that metadata-only
                    # discrepancy as an attachment mutation.
                    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)

                expected_hash = (asset or {}).get("content_hash")
                if (
                    len(data) != before.st_size
                    or stamp(before) != stamp(after)
                    or content_identity(before) != content_identity(current)
                    or type(expected_hash) is not str
                    or not re.fullmatch(r"[0-9a-f]{64}", expected_hash)
                    or sha256_hex(data) != expected_hash
                ):
                    raise ValueError("Image attachment changed while loading.")
                if cancelled is not None and cancelled():
                    raise InterruptedError("vision attachment loading cancelled")
                return data, str(
                    (asset or {}).get("mime_type")
                    or item.get("mime_type")
                    or "image/png"
                )
        return None

    @staticmethod
    def _validate_vision_attachment_count(
        attachments: list[dict[str, Any]] | None,
    ) -> None:
        if attachments is not None and type(attachments) is not list:
            raise ValueError("attachments must be a list")
        if attachments is not None and len(attachments) > 12:
            raise ValueError("A chat turn can include at most twelve attachments.")
        count = sum(
            1
            for item in attachments or []
            if isinstance(item, dict) and item.get("media_type") == "image"
        )
        if count > 1:
            raise ValueError(
                "Chat currently supports one image attachment per turn; "
                "multiple images cannot be sent to the vision provider."
            )

    @staticmethod
    def _select_conversation_memory(
        messages: list[dict[str, Any]],
        *,
        query: str,
        limit: int = 48,
    ) -> str:
        if not messages:
            return ""
        query_terms = {term for term in _memory_terms(query) if len(term) > 2}
        ranked: list[tuple[int, int, dict[str, Any]]] = []
        for index, message in enumerate(messages):
            content = " ".join(str(message.get("content", "")).split())
            if not content:
                continue
            terms = set(_memory_terms(content))
            score = len(query_terms & terms) * 20
            if message.get("role") == "user":
                score += 3
            if any(
                marker in content.lower()
                for marker in (
                    "remember",
                    "prefer",
                    "my name",
                    "always",
                    "never",
                    "important",
                )
            ):
                score += 12
            ranked.append((score, index, message))
        selected = sorted(ranked, key=lambda item: (item[0], item[1]), reverse=True)[
            : max(1, min(limit, 80))
        ]
        selected.sort(key=lambda item: item[1])
        return "\n".join(
            f"- {str(item.get('role', 'message'))}: {' '.join(str(item.get('content', '')).split())[:700]}"
            for _, _, item in selected
        )

    @staticmethod
    def _attachment_records(
        attachments: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        records = []
        for item in attachments or []:
            if not isinstance(item, dict):
                continue
            records.append(
                {
                    "id": str(item.get("id") or item.get("asset_id") or ""),
                    "name": str(
                        item.get("name") or item.get("filename") or "attachment"
                    ),
                    "media_type": str(item.get("media_type") or "document"),
                    "mime_type": str(item.get("mime_type") or ""),
                }
            )
        return records[:12]

    def _resolve_attachments(
        self,
        attachments: list[dict[str, Any]] | None,
        *,
        project: str = "default",
        owner: str = "",
    ) -> list[dict[str, Any]]:
        # Reject unsupported multi-image turns before resolving metadata or
        # persisting the message; _vision_attachment repeats this at the
        # direct execution boundary for callers that bypass this resolver.
        self._validate_vision_attachment_count(attachments)
        resolved = []
        for item in attachments or []:
            if not isinstance(item, dict):
                continue
            record = dict(item)
            asset_id = str(record.get("id") or record.get("asset_id") or "").strip()
            extracted = str(
                record.get("extracted_text") or record.get("content") or ""
            ).strip()
            if asset_id and not _usable_attachment_text(extracted):
                asset = self._owned_asset(asset_id, project=project, owner=owner)
                if asset is None:
                    resolved.append(record)
                    continue
                analyses = self.media.analyses(
                    project=str(asset.get("project") or project),
                    asset_id=asset_id,
                    limit=1,
                    owner=str(asset.get("owner") or ""),
                )
                analysis = analyses[0] if analyses else {}
                candidate = str(analysis.get("extracted_text", "")).strip()
                stored_suffix = Path(str(asset.get("stored_path", ""))).suffix.lower()
                # A PDF already scanned (e.g. an image-only one) is not re-analysed on
                # every resolve: each pass would add another analysis row and audit event.
                if (
                    str(asset.get("media_type", record.get("media_type", "")))
                    == "document"
                    and not _usable_attachment_text(candidate)
                    and stored_suffix == ".pdf"
                    and analysis.get("analyzer") != "local-pdf-text-scan"
                ):
                    try:
                        analysis = self.media.analyze_asset(
                            asset_id,
                            project=project,
                            owner=str(asset.get("owner") or ""),
                        )
                        candidate = str(analysis.get("extracted_text", "")).strip()
                    except (OSError, ValueError):
                        candidate = ""
                if _usable_attachment_text(candidate):
                    record["extracted_text"] = candidate[:50_000]
                    record["summary"] = str(
                        analysis.get("summary", record.get("summary", ""))
                    )
            resolved.append(record)
        return resolved[:12]

    def _owned_asset(
        self, asset_id: str, *, project: str, owner: str
    ) -> dict[str, Any] | None:
        """Treat legacy ownerless uploads as local without granting global access."""
        asset = self.media.get_asset(
            asset_id, project=project, owner=owner if owner not in {"", "local"} else ""
        )
        if asset is None or (str(asset.get("owner") or "local") != (owner or "local")):
            return None
        return asset

    def read_code_attachment(
        self, asset_id: str, *, project: str = "default", owner: str = ""
    ) -> dict[str, str]:
        """Return verified UTF-8 source from an uploaded chat file for CodeQ."""
        if type(asset_id) is not str or not asset_id or len(asset_id) > 256:
            raise ValueError("a valid chat attachment ID is required")
        asset = self._owned_asset(asset_id, project=project, owner=owner)
        if asset is None:
            raise ValueError("This attachment is not an admitted text source file.")
        result = self.media.read_code_asset(
            asset_id, project=project, owner=str(asset.get("owner") or "")
        )
        if result is None:
            raise ValueError("This attachment is not an admitted text source file.")
        asset, content = result
        name = str(asset.get("title") or "attached-source").strip()
        suffix = Path(str(asset.get("stored_path", ""))).suffix.lower()
        if suffix and not name.lower().endswith(suffix):
            name = Path(name).stem + suffix
        return {"name": name[:180], "content": content}

    def _historical_attachments(
        self,
        history: list[dict[str, Any]],
        current: list[dict[str, Any]] | None,
        *,
        project: str = "default",
        owner: str = "",
    ) -> list[dict[str, Any]]:
        current_ids = {
            str(item.get("id") or item.get("asset_id") or "")
            for item in current or []
            if isinstance(item, dict)
        }
        selected = []
        seen = set(current_ids)
        has_image = any(
            isinstance(item, dict) and item.get("media_type") == "image"
            for item in current or []
        )
        for message in reversed(history):
            metadata = (
                message.get("metadata")
                if isinstance(message.get("metadata"), dict)
                else {}
            )
            for item in reversed(
                metadata.get("attachments", [])
                if isinstance(metadata.get("attachments"), list)
                else []
            ):
                if not isinstance(item, dict):
                    continue
                asset_id = str(item.get("id") or item.get("asset_id") or "").strip()
                if not asset_id or asset_id in seen:
                    continue
                if item.get("media_type") == "image":
                    if has_image:
                        continue
                    has_image = True
                seen.add(asset_id)
                selected.append(item)
                if len(selected) >= 3:
                    return self._resolve_attachments(
                        selected, project=project, owner=owner
                    )
        return self._resolve_attachments(selected, project=project, owner=owner)

    def _attachment_context(
        self,
        attachments: list[dict[str, Any]] | None,
        *,
        project: str = "default",
        owner: str = "",
    ) -> str:
        blocks = []
        for index, item in enumerate(
            self._resolve_attachments(attachments, project=project, owner=owner),
            start=1,
        ):
            if not isinstance(item, dict):
                continue
            name = str(
                item.get("name") or item.get("filename") or f"attachment-{index}"
            )
            summary = " ".join(str(item.get("summary") or "").split())
            extracted = str(
                item.get("extracted_text") or item.get("content") or ""
            ).strip()
            findings = (
                item.get("findings") if isinstance(item.get("findings"), dict) else {}
            )
            details = json.dumps(findings, sort_keys=True)[:1800] if findings else ""
            evidence = (
                extracted[:14_000]
                if _usable_attachment_text(extracted)
                else summary or details or "No readable text was extracted."
            )
            blocks.append(f"[Attachment {index}: {name}]\n{evidence}")
        return "\n\n".join(blocks[:12])

    def _project_conversation_memory(
        self,
        *,
        project: str,
        current_conversation_id: str,
        current_query: str,
        limit: int = 12,
    ) -> str:
        events = self.store.list_events(project=project, limit=160)
        relevant = (
            self.context.search(current_query, project=project, limit=12)
            if current_query.strip()
            else []
        )
        ordered = [*relevant, *events]
        selected: list[str] = []
        seen: set[str] = set()
        for item in ordered:
            metadata = (
                item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            )
            if (
                str(item.get("type", "")) != "conversation"
                or metadata.get("role") != "user"
            ):
                continue
            content = " ".join(str(item.get("content", "")).split())
            if not content or content.casefold() == current_query.strip().casefold():
                continue
            key = content.casefold()
            if key in seen:
                continue
            seen.add(key)
            origin = (
                "this conversation"
                if metadata.get("conversation_id") == current_conversation_id
                else "another conversation"
            )
            selected.append(f"- ({origin}) {content[:500]}")
            if len(selected) >= max(1, min(limit, 30)):
                break
        return "\n".join(selected)


def _memory_terms(value: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9_'-]{1,}", str(value).lower())


def _denies_attachment_access(value: str) -> bool:
    text = " ".join(str(value).lower().split())
    return bool(
        re.search(
            r"\b(?:unable|cannot|can't|can not)\b.{0,80}\b(?:access|process|read|open)\b.{0,50}\battachments?\b",
            text,
        )
    )


def _usable_attachment_text(value: str) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    printable = sum(
        character.isprintable() or character in "\n\r\t" for character in text
    )
    controls = sum(
        ord(character) < 32 and character not in "\n\r\t" for character in text
    )
    letters = sum(character.isalpha() for character in text)
    return (
        printable / len(text) >= 0.92 and letters / len(text) >= 0.20 and controls == 0
    )
