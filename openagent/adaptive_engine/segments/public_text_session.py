"""State ownership shared by the native public Segment/Edge text decoders."""

from contextlib import contextmanager
from functools import wraps

from .segment_edge_runtime import _cancel_requested


class _Cancellation:
    def __init__(self, callback):
        self.callback = callback

    def is_set(self):
        if self.callback is None:
            return False
        # This wrapper consumes a Python cancellation predicate, not an ABI
        # callback. Normalize its ordinary truthy/falsey result to the exact
        # integer wire values before sharing the ABI validator.
        return _cancel_requested(lambda _user: int(bool(self.callback())), None)


def _exclusive(operation):
    """Serialize public transactions and reject callback-driven reentry."""

    @wraps(operation)
    def owned(self, *args, **kwargs):
        with self._lock:
            if getattr(self, "_executing", False):
                raise RuntimeError(self._REENTRY_MESSAGE)
            self._executing = True
            try:
                return operation(self, *args, **kwargs)
            finally:
                self._executing = False

    return owned


def contiguous_layer_partitions(pairs, layers, *, order_message, end_message):
    """``pairs`` as tuples that cover ``range(layers)`` in order without gaps."""
    partitions = []
    cursor = 0
    for pair in pairs:
        if (
            type(pair) not in (tuple, list)
            or len(pair) != 2
            or any(type(v) is not int for v in pair)
            or pair[0] != cursor
            or not cursor < pair[1] <= layers
        ):
            raise ValueError(order_message)
        partitions.append(tuple(pair))
        cursor = pair[1]
    if cursor != layers:
        raise ValueError(end_message)
    return tuple(partitions)


class PublicTextSession:
    """Owner of one public adapter bank (``owner``) and its ``execution``.

    The subclass sets ``_lock``, ``_closed``, ``owner``, ``execution``,
    ``implementation``, ``family`` and the message attributes below.
    """

    native_range_execution = True
    _REENTRY_MESSAGE = "native public transaction owns continuation state"
    _CLOSED_MESSAGE = "closed native public text decoder"
    _IDENTITY_MESSAGE = "native public ABI identity is derived from the admitted model and cannot be overridden"
    _ROLLBACK_NOTE = "native public text rollback failed: "
    _RETAINED_NOTE = "native text snapshot cleanup retained: "
    _DISPOSAL_ROLLBACK_NOTE = (
        "native text state rollback after snapshot cleanup failure failed: "
    )

    @property
    def identity(self):
        with self._lock:
            self._check()
            return self.execution.identity

    @identity.setter
    def identity(self, value):
        with self._lock:
            self._check()
            # Snapshot identity belongs to the admitted model.
            if value != self.execution.identity:
                raise ValueError(self._IDENTITY_MESSAGE)

    @property
    def position(self):
        with self._lock:
            self._check()
            return self.execution.position

    def _check(self):
        if self._closed or self.execution is None:
            raise RuntimeError(self._CLOSED_MESSAGE)

    @contextmanager
    def _transaction(self, use_cache):
        """Roll the native state back unless the whole request commits."""
        from ..failure_reporting import add_failure_note, failure_summary

        receipt = self.execution.snapshot()
        primary = None
        try:
            if not use_cache:
                self.execution.reset()
            yield
            if not use_cache:
                self.execution.restore(receipt)
        except BaseException as error:
            primary = error
            try:
                self.execution.restore(receipt)
            except BaseException as failure:
                add_failure_note(error, self._ROLLBACK_NOTE + failure_summary(failure))
            raise
        finally:
            try:
                self.execution.release_snapshot(receipt)
            except BaseException as failure:
                if primary is not None:
                    add_failure_note(
                        primary, self._RETAINED_NOTE + failure_summary(failure)
                    )
                else:
                    # Snapshot disposal is part of request commit: callers must
                    # not see a failed request while the native KV state
                    # silently remains advanced. The still-owned receipt stays
                    # for executor cleanup retry.
                    try:
                        self.execution.restore(receipt)
                    except BaseException as rollback:
                        add_failure_note(
                            failure,
                            self._DISPOSAL_ROLLBACK_NOTE + failure_summary(rollback),
                        )
                    raise failure

    @_exclusive
    def snapshot(self):
        self._check()
        return self.execution.snapshot()

    @_exclusive
    def restore(self, receipt):
        self._check()
        return self.execution.restore(receipt)

    @_exclusive
    def release_snapshot(self, receipt):
        self._check()
        return self.execution.release_snapshot(receipt)

    @_exclusive
    def reset(self):
        self._check()
        return self.execution.reset()

    @_exclusive
    def write_cache(self, output, *, max_bytes):
        self._check()
        return self.execution.write_cache(output, max_bytes=max_bytes)

    @_exclusive
    def restore_cache(self, source, *, max_bytes, **options):
        self._check()
        return self.execution.restore_cache(source, max_bytes=max_bytes, **options)

    def status(self):
        with self._lock:
            self._check()
            return dict(
                self.execution.status(),
                implementation=self.implementation,
                family=self.family,
            )

    @_exclusive
    def close(self):
        with self._lock:
            if self._closed:
                return
            if self.execution is not None:
                self.execution.close()
                self.execution = None
            if self.owner is not None:
                self.owner.close()
                self.owner = None
            self._closed = True
