"""Lifecycle shared by the local publisher operator sessions.

``native_family_cli`` (text) and ``native_conditional_cli`` (media) own different
model banks but admit, stream, continue and tear down requests the same way.
"""

import hashlib
import json
import os
from functools import wraps

from ..execution_service import ExecutionCancelled, _admit_checkpoint_publication
from ..recovery.session_recovery import _path
from .native_library_identity import _stamp

_STOP_PREFIX_SYNTAX = "stop prefixes require comma-separated token IDs"


class _Cancellation:
    def __init__(self, callback):
        if callback is not None and not callable(callback):
            raise TypeError("callable native cancellation required")
        self.callback = callback

    def is_set(self):
        return bool(self.callback and self.callback())


def _reject_session_reentry(method):
    """Serialize public lifecycle calls and reject same-thread callback reentry."""

    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._lock:
            if self._request_active:
                raise RuntimeError(
                    self._SESSION_NAME + " session lifecycle reentry is not admitted"
                )
            self._request_active = True
            primary = None
            try:
                return method(self, *args, **kwargs)
            except BaseException as error:
                primary = error
                raise
            finally:
                cleanup = getattr(self, "_request_media_cleanup", None)
                self._request_media_cleanup = None
                try:
                    if callable(cleanup):
                        try:
                            cleanup()
                        except BaseException as failure:
                            if primary is None:
                                raise
                            from ..failure_reporting import (
                                add_failure_note,
                                failure_summary,
                            )

                            add_failure_note(
                                primary,
                                "publisher media cleanup failed: "
                                + failure_summary(failure),
                            )
                finally:
                    self._request_active = False

    return guarded


def parse_stop_prefix(raw):
    """One ``"1,2,3"`` argument as a token-ID tuple; bounds are the caller's."""
    try:
        parts = raw.split(",")
        if not raw or any(not value.strip() for value in parts):
            raise ValueError(_STOP_PREFIX_SYNTAX)
        return tuple(int(value.strip()) for value in parts)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(_STOP_PREFIX_SYNTAX) from error


def parse_stop_prefixes(raw_values, vocabulary, *, invalid, unique):
    """At most 64 distinct stop prefixes of 1..128 in-vocabulary token IDs."""
    prefixes = []
    for raw in raw_values:
        prefix = parse_stop_prefix(raw)
        if (
            not prefix
            or len(prefix) > 128
            or any(token < 0 or token >= vocabulary for token in prefix)
        ):
            raise ValueError(invalid)
        prefixes.append(prefix)
    if len(prefixes) > 64 or len(set(prefixes)) != len(prefixes):
        raise ValueError(unique)
    return prefixes


def sampling_policy(args):
    from ..sampling import SamplingPolicy

    return SamplingPolicy(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        frequency_penalty=args.frequency_penalty,
        presence_penalty=args.presence_penalty,
        seed=args.seed,
    )


def hash_stable_file(path, before, digest, cancel, *, noun, cancelled_message):
    """Feed one artifact into ``digest``, refusing a file that changes meanwhile.

    Returns ``(stamp_after, content_sha256_hex)``.
    """
    content = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        if _stamp(os.fstat(stream.fileno())) != _stamp(before):
            raise ValueError(noun + " artifact changed during opening")
        for chunk in iter(lambda: stream.read(1024**2), b""):
            if cancel.is_set():
                raise ExecutionCancelled(cancelled_message)
            count += len(chunk)
            if count > before.st_size:
                raise ValueError(noun + " artifact grew during admission")
            digest.update(chunk)
            content.update(chunk)
        if count != before.st_size or _stamp(os.fstat(stream.fileno())) != _stamp(
            before
        ):
            raise ValueError(noun + " artifact changed during reading")
    after = _path(path).stat()
    if _stamp(before) != _stamp(after):
        raise ValueError(noun + " artifact changed during admission")
    return _stamp(after), content.hexdigest()


def cleanup_failed_session(error, close, message):
    """Run a failed constructor's pending cleanups, retaining any that fail."""
    previous = getattr(error, "cleanup", None)
    pending = ([previous] if callable(previous) and previous != close else []) + [close]

    def cleanup_session():
        while pending:
            pending[0]()
            pending.pop(0)

    try:
        cleanup_session()
    except BaseException as failure:
        from ..failure_reporting import retain_cleanup_failure

        retain_cleanup_failure(error, cleanup_session, failure, message)


def require_cache_budget(args, message):
    if args.restore_cache is not None or args.save_cache is not None:
        if type(args.cache_mib) is not int or args.cache_mib <= 0:
            raise ValueError(message)


def provisional_token_events(emit):
    def event(value):
        if emit is not None and value.get("event") == "generation.token":
            # A later callback or checkpoint failure can still roll back this
            # request's executor transaction. Mark streamed output as
            # provisional rather than implying durability.
            emit(dict(event="tokens", token_ids=[value["token_id"]], committed=False))

    return event


class PublisherSessionLifecycle:
    """Continuation and recovery half of a publisher session.

    The subclass owns ``_lock``, ``_request_active``, ``_closed``, ``service``,
    ``session_id``, ``tokenizer``, ``family``, ``checkpoint_identity`` and
    ``_artifacts_unchanged()``.
    """

    _SESSION_NAME = "publisher"
    _CLOSED_MESSAGE = "publisher session is closed"
    _OWNER_MESSAGE = "open matching continuation owner required"

    def _restore_or_reset(self, args):
        if args.restore_cache is not None:
            self.service.load_session_cache(
                self.session_id, args.restore_cache, max_bytes=args.cache_mib * 1024**2
            )
        elif not args.continue_session:
            self.service.reset(self.session_id)

    def _save_cache(self, args):
        if args.save_cache is None:
            return None
        return self.service.save_session_cache(
            self.session_id, args.save_cache, max_bytes=args.cache_mib * 1024**2
        )

    def _require_open(self):
        if self._closed:
            raise RuntimeError(self._CLOSED_MESSAGE)
        self._artifacts_unchanged()

    @_reject_session_reentry
    def resume_generation(
        self,
        source,
        *,
        max_bytes,
        max_new_tokens=None,
        emit=None,
        cancelled=None,
        checkpoint_sink=None,
        max_checkpoint_bytes=0,
    ):
        with self._lock:
            _admit_checkpoint_publication(checkpoint_sink, max_checkpoint_bytes)
            self._require_open()
            if max_new_tokens is not None and (
                type(max_new_tokens) is not int
                or not 1 <= max_new_tokens <= self.service.limits.max_new_tokens
            ):
                raise ValueError("admitted positive generation continuation required")
            cancel = _Cancellation(cancelled)
            boundary = self.service.restore_generation_checkpoint(
                self.session_id,
                source,
                max_bytes=max_bytes,
                cancel=cancel,
                application_identity=self.checkpoint_identity,
            )
            generated_events = []
            if emit is not None:
                emit(
                    dict(
                        event="recovered",
                        token_ids=[],
                        text="",
                        stop_prefixes=[
                            list(prefix) for prefix in boundary.stop_prefixes
                        ],
                        recovered=True,
                    )
                )

            def event(value):
                if emit is not None and value.get("event") == "generation.token":
                    generated_events.append(value["token_id"])
                    emit(
                        dict(
                            event="tokens",
                            token_ids=[value["token_id"]],
                            text=self.tokenizer.decode(
                                generated_events, skip_special_tokens=True
                            ),
                            committed=False,
                        )
                    )

            result = self.service.resume_generation(
                self.session_id,
                boundary,
                max_new_tokens=max_new_tokens,
                cancel=cancel,
                on_event=event,
                checkpoint_sink=checkpoint_sink,
                max_checkpoint_bytes=max_checkpoint_bytes,
                application_identity=self.checkpoint_identity,
            )
            generated = list(result.token_ids)
            return dict(
                generated_ids=generated,
                text=self.tokenizer.decode(generated, skip_special_tokens=True),
                family=self.family,
                checkpoint_identity=self.checkpoint_identity,
                finish_reason=result.finish_reason,
                stop_prefixes=[list(prefix) for prefix in boundary.stop_prefixes],
                context_tokens=result.context_tokens,
                numerical_parity_verified=False,
                platform_certified=False,
            )

    @_reject_session_reentry
    def continuation_store(
        self,
        directory,
        *,
        max_entries,
        max_total_bytes,
        max_cache_bytes,
        expiry_seconds=None,
        indexed=True,
    ):
        from ..recovery.continuation_store import DurableContinuationStore
        from ..recovery.indexed_continuation_store import IndexedContinuationStore

        with self._lock:
            self._require_open()
            if type(indexed) is not bool:
                raise ValueError("explicit boolean continuation index policy required")
            factory = IndexedContinuationStore if indexed else DurableContinuationStore
            return factory(
                directory,
                model_identity=self.checkpoint_identity,
                max_entries=max_entries,
                max_total_bytes=max_total_bytes,
                max_cache_bytes=max_cache_bytes,
                expiry_seconds=expiry_seconds,
            )

    def _require_continuation_owner(self, store):
        if self._closed or store.identity != self.checkpoint_identity:
            raise ValueError(self._OWNER_MESSAGE)
        self._artifacts_unchanged()

    @_reject_session_reentry
    def save_continuation(self, store, key):
        with self._lock:
            self._require_continuation_owner(store)
            return store.save(self.service, self.session_id, key)

    @_reject_session_reentry
    def recover_continuation(self, store, key):
        with self._lock:
            self._require_continuation_owner(store)
            # Single-resident services recover in place under their session lock;
            # opening a second decoder would exceed the admitted model count.
            return store.recover_into(self.service, self.session_id, key)


def run_publisher_cli(args, session_type):
    """Run one request through a fresh session and print its result."""
    session = session_type(args)
    try:
        print(json.dumps(session.run(args), sort_keys=True, allow_nan=False))
    finally:
        session.close()
    return 0
