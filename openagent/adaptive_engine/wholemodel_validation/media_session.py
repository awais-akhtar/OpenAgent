"""Owned-executor lifecycle shared by the K3 and Qwen media observation sessions."""

from pathlib import Path


def pinned_config_path(root, pins, name, *, missing, unpinned):
    """``root/name`` only if it stays in ``root`` and is pinned as a config artifact."""
    if type(name) is not str or not name:
        raise ValueError(missing)
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not any(
        row["kind"] == "config" and Path(row["resolved_path"]) == path for row in pins
    ):
        raise ValueError(unpinned)
    return path


def require_source_pins(pins, sources):
    """Refuse a media comparison whose implementation files are not pinned, naming each one."""
    pinned = {
        Path(row.get("resolved_path", ""))
        for row in pins
        if row.get("kind") == "source"
    }
    missing = [
        str(path)
        for path in dict.fromkeys(Path(item).resolve(strict=True) for item in sources)
        if path not in pinned
    ]
    if missing:
        raise ValueError(
            "media comparison implementation sources must be pinned as source artifacts; "
            "missing pin for: " + ", ".join(missing)
        )


class TransactionalMediaSession:
    """Snapshot/rollback around one executor.

    The subclass sets ``executor`` and ``closed = failed = False``.
    """

    _INACTIVE_MESSAGE = "failed or closed media session"

    @property
    def position(self):
        return self.executor.position

    def _active(self):
        if self.failed or self.closed:
            raise RuntimeError(self._INACTIVE_MESSAGE)

    def _transaction(self, operation):
        """Run ``operation``; a failure restores the prior executor state."""
        self._active()
        before = self.executor.snapshot()
        primary = None
        try:
            return operation()
        except BaseException as failure:
            primary = failure
            try:
                self.executor.restore(before)
            except BaseException as rollback:
                self.failed = True
                failure.add_note("media observation rollback failed: " + repr(rollback))
            raise
        finally:
            try:
                self.executor.release_snapshot(before)
            except BaseException as cleanup:
                self.failed = True
                if primary is None:
                    raise
                primary.add_note(
                    "media observation snapshot release failed: " + repr(cleanup)
                )

    def snapshot(self):
        self._active()
        return self.executor.snapshot()

    def restore(self, snapshot):
        self._active()
        self.executor.restore(snapshot)

    def release_snapshot(self, snapshot):
        self._active()
        self.executor.release_snapshot(snapshot)


def session_or_close(executor, build):
    """``build()`` a session that takes ownership of ``executor``, else close it."""
    try:
        return build()
    except BaseException as primary:
        try:
            executor.close()
        except BaseException as cleanup:
            primary.cleanup = executor.close
            primary.add_note("media factory cleanup retained: " + repr(cleanup))
        raise
