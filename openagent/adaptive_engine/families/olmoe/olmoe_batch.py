"""Single-worker OLMoE batches with shared weights and isolated KV state."""

from __future__ import annotations

import threading
import weakref
from typing import Any, Sequence

import numpy as np

from ...engine_checks import env_positive_int
from .olmoe import OlmoeModel, _rms_norm, _rope, _softmax


def _token_vector(tokens, *, allow_empty: bool = False) -> np.ndarray:
    ids = np.asarray(tokens, dtype=object)
    if (
        ids.ndim != 1
        or (not ids.size and not allow_empty)
        or any(
            not isinstance(token, (int, np.integer))
            or isinstance(token, (bool, np.bool_))
            for token in ids
        )
    ):
        message = (
            "tokens must be an integer vector"
            if allow_empty
            else "tokens must be a nonempty integer vector"
        )
        raise ValueError(message)
    return ids


DEFAULT_MAX_SESSIONS = 32
DEFAULT_MAX_KV_BYTES = 4 << 30


class SessionKvAdmission:
    """Count and byte limits on live KV sessions; shared by every OLMoE session owner."""

    def __init__(
        self,
        *,
        env_prefix: str,
        label: str,
        max_sessions: int | None = None,
        max_kv_bytes: int | None = None,
    ) -> None:
        if max_sessions is None:
            max_sessions = env_positive_int(
                f"{env_prefix}_MAX_SESSIONS", DEFAULT_MAX_SESSIONS
            )
        if max_kv_bytes is None:
            max_kv_bytes = env_positive_int(
                f"{env_prefix}_MAX_KV_BYTES", DEFAULT_MAX_KV_BYTES
            )
        if (
            type(max_sessions) is not int
            or max_sessions <= 0
            or type(max_kv_bytes) is not int
            or max_kv_bytes <= 0
        ):
            raise ValueError("session and KV byte limits must be positive integers")
        self.label, self.max_sessions, self.max_kv_bytes = (
            label,
            max_sessions,
            max_kv_bytes,
        )
        self._lock = threading.Lock()
        self.live_sessions = 0
        self.live_kv_bytes = 0

    def admit(self, nbytes: int) -> None:
        with self._lock:
            if self.live_sessions + 1 > self.max_sessions:
                raise MemoryError(
                    f"{self.label} session limit reached ({self.max_sessions}); close a session first"
                )
            if self.live_kv_bytes + nbytes > self.max_kv_bytes:
                raise MemoryError(
                    f"{self.label} KV admission exceeded: {self.live_kv_bytes + nbytes} bytes "
                    f"requested of {self.max_kv_bytes}; close a session or lower the context"
                )
            self.live_sessions += 1
            self.live_kv_bytes += nbytes

    def release(self, nbytes: int) -> None:
        with self._lock:
            self.live_sessions -= 1
            self.live_kv_bytes -= nbytes


class OlmoeBatchSession:
    """An independently resumable sequence owned by one batch engine."""

    def __init__(self, engine: OlmoeBatch, context_tokens: int) -> None:
        self._engine = engine
        self.config = engine.model.config
        self.manifest = engine.model.manifest
        self._state_identity = engine.model._state_identity
        self.context_tokens = context_tokens
        shape = (
            self.config.num_key_value_heads,
            context_tokens,
            self.config.hidden_size // self.config.num_attention_heads,
        )
        nbytes = 2 * self.config.num_hidden_layers * int(np.prod(shape)) * 4
        # Admission happens before the allocation; the finalizer returns the
        # reservation when the session is closed or garbage collected.
        engine._admit_session(nbytes)
        self._finalizer = weakref.finalize(self, engine._release_session, nbytes)
        try:
            self._k = [
                np.zeros(shape, dtype=np.float32)
                for _ in range(self.config.num_hidden_layers)
            ]
            self._v = [np.zeros_like(key) for key in self._k]
        except BaseException:
            self._finalizer()
            raise
        self.kv_bytes = nbytes
        self.position = 0

    def close(self) -> None:
        """Drop this session's KV buffers and return its admission reservation."""
        self._k = []
        self._v = []
        self.position = 0
        self._finalizer()

    def reset(self) -> None:
        OlmoeModel.reset(self)

    def snapshot_state(self) -> dict[str, Any]:
        return OlmoeModel.snapshot_state(self)

    def restore_state(self, state: dict[str, Any]) -> None:
        OlmoeModel.restore_state(self, state)


class OlmoeBatch:
    """Borrow a model's dense weights and expert runtime; never its KV buffers.

    The caller owns the model lifetime and schedules calls on a single worker.
    No concurrent calls or session mutations are supported. Each forward appends
    one nonempty token chunk per session and returns its last-token logits.
    Context capacity is per session; expert cache budgeting remains on the model.
    """

    def __init__(
        self,
        model: OlmoeModel,
        *,
        max_sessions: int | None = None,
        max_kv_bytes: int | None = None,
    ) -> None:
        self.model = model
        self._kv = SessionKvAdmission(
            env_prefix="OPENAGENT_OLMOE_BATCH",
            label="OLMoE batch",
            max_sessions=max_sessions,
            max_kv_bytes=max_kv_bytes,
        )
        self.max_sessions = self._kv.max_sessions
        self.max_kv_bytes = self._kv.max_kv_bytes

    def _admit_session(self, nbytes: int) -> None:
        self._kv.admit(nbytes)

    def _release_session(self, nbytes: int) -> None:
        self._kv.release(nbytes)

    def create_session(self, *, context_tokens: int | None = None) -> OlmoeBatchSession:
        capacity = (
            self.model.context_tokens if context_tokens is None else context_tokens
        )
        if (
            not isinstance(capacity, int)
            or isinstance(capacity, bool)
            or not 0 < capacity <= self.model.context_tokens
        ):
            raise ValueError("session context capacity must fit the model")
        return OlmoeBatchSession(self, capacity)

    def step(self, sessions: Sequence[OlmoeBatchSession], token_ids) -> np.ndarray:
        """Append exactly one token per session, returning [batch, vocabulary]."""
        ids = _token_vector(token_ids)
        return self.forward(sessions, [[token] for token in ids])

    def forward(
        self, sessions: Sequence[OlmoeBatchSession], token_batches
    ) -> np.ndarray:
        sessions = list(sessions)
        batches = list(token_batches)
        if not sessions or len(sessions) != len(batches):
            raise ValueError(
                "sessions and token batches must have equal nonzero length"
            )
        if len({id(session) for session in sessions}) != len(sessions):
            raise ValueError("a session may appear only once in a batch")
        config = self.model.config
        validated = []
        for session, tokens in zip(sessions, batches):
            if (
                not isinstance(session, OlmoeBatchSession)
                or session._engine is not self
            ):
                raise ValueError("session belongs to a different batch engine")
            if not session._finalizer.alive:
                raise ValueError("session is closed")
            ids = _token_vector(tokens)
            if np.any(ids < 0) or np.any(ids >= config.vocab_size):
                raise ValueError("token id is outside the OLMoE vocabulary")
            if session.position + ids.size > session.context_tokens:
                raise ValueError("OLMoE context capacity exceeded")
            validated.append(ids.astype(np.int64))
        boundaries = np.cumsum([0] + [len(ids) for ids in validated])
        if boundaries[-1] > self.model._file_forward_tokens:
            raise ValueError("OLMoE batch exceeds the file-backed RAM admission")
        x = self.model.embed.rows(np.concatenate(validated))
        pending = []
        head_dim = config.hidden_size // config.num_attention_heads
        groups = config.num_attention_heads // config.num_key_value_heads
        scale = np.float32(1.0 / np.sqrt(head_dim))
        for index in range(config.num_hidden_layers):
            # As in serial decoding, only one layer's dense weights are held at a time.
            self.model._file_layer_resident_bytes(index)
            layer = self.model._load_layer(index)
            try:
                normalized = _rms_norm(x, layer["input_norm"], config.rms_norm_eps)
                q = _rms_norm(
                    normalized @ layer["q"].T, layer["q_norm"], config.rms_norm_eps
                )
                k = _rms_norm(
                    normalized @ layer["k"].T, layer["k_norm"], config.rms_norm_eps
                )
                v = normalized @ layer["v"].T
                context = np.empty_like(q)
                layer_pending = []
                for session, begin, end in zip(
                    sessions, boundaries[:-1], boundaries[1:]
                ):
                    count = end - begin
                    start = session.position
                    positions = np.arange(start, start + count, dtype=np.float32)
                    queries = _rope(
                        q[begin:end].reshape(
                            count, config.num_attention_heads, head_dim
                        ),
                        positions,
                        config.rope_theta,
                    )
                    new_keys = _rope(
                        k[begin:end].reshape(
                            count, config.num_key_value_heads, head_dim
                        ),
                        positions,
                        config.rope_theta,
                    ).transpose(1, 0, 2)
                    new_values = (
                        v[begin:end]
                        .reshape(count, config.num_key_value_heads, head_dim)
                        .transpose(1, 0, 2)
                    )
                    keys = np.repeat(
                        np.concatenate(
                            (session._k[index][:, :start], new_keys), axis=1
                        ),
                        groups,
                        axis=0,
                    )
                    values = np.repeat(
                        np.concatenate(
                            (session._v[index][:, :start], new_values), axis=1
                        ),
                        groups,
                        axis=0,
                    )
                    for row in range(count):
                        available = start + row + 1
                        scores = (
                            np.einsum("hd,htd->ht", queries[row], keys[:, :available])
                            * scale
                        )
                        context[begin + row] = np.einsum(
                            "ht,htd->hd", _softmax(scores), values[:, :available]
                        ).reshape(-1)
                    layer_pending.append((new_keys, new_values))
                pending.append(layer_pending)
                x += context @ layer["o"].T
                normalized = _rms_norm(x, layer["post_norm"], config.rms_norm_eps)
                probabilities = _softmax(normalized @ layer["router"].T)
                order = np.argsort(-probabilities, axis=1, kind="stable")[
                    :, : config.num_experts_per_tok
                ]
                weights = np.take_along_axis(probabilities, order, axis=1)
                if config.norm_topk_prob:
                    weights /= np.sum(weights, axis=1, keepdims=True)
                routes = [
                    [(str(expert), float(weight)) for expert, weight in zip(ids, row)]
                    for ids, row in zip(order, weights)
                ]
                x += self.model.experts.execute_batch(
                    f"model.layers.{index}", normalized, routes
                )
            finally:
                layer.clear()
                self.model._active_layer_bytes = 0
        final = _rms_norm(
            x[boundaries[1:] - 1], self.model.final_norm, config.rms_norm_eps
        )
        logits = self.model.lm_head.project(final.T).T
        # Keep all session state untouched until every layer and the head succeed.
        for index, layer_pending in enumerate(pending):
            for session, (keys, values) in zip(sessions, layer_pending):
                start = session.position
                session._k[index][:, start : start + keys.shape[1]] = keys
                session._v[index][:, start : start + values.shape[1]] = values
        for session, ids in zip(sessions, validated):
            session.position += len(ids)
        return logits
