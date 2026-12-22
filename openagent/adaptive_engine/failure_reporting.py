"""Exception diagnostics that cannot replace the failure being reported."""

import traceback


def failure_summary(failure, *, limit=512):
    """Return bounded type-only diagnostics without calling exception formatters."""
    if type(limit) is not int or limit <= 0:
        limit = 512
    try:
        name = type(failure).__name__
    except BaseException:
        name = "BaseException"
    if type(name) is not str or not name or len(name) > 128:
        name = "BaseException"
    return (name + ": failure details omitted")[:limit]


def failure_detail(failure, *, limit=2048):
    """Preserve ordinary exception text, but fall back safely if it is hostile."""
    if type(limit) is not int or limit <= 0:
        limit = 2048
    try:
        detail = str(failure)
    except BaseException:
        return failure_summary(failure, limit=limit)
    if type(detail) is not str:
        return failure_summary(failure, limit=limit)
    return detail[:limit] if detail else failure_summary(failure, limit=limit)


def add_failure_note(primary, note):
    """Attach a note best-effort using the builtin method, never masking primary."""
    try:
        BaseException.add_note(primary, note)
    except BaseException:
        pass


def accumulate_failure(primary, failure, label):
    """Select the first failure and annotate it with each later failure."""
    if primary is None:
        return failure
    add_failure_note(primary, label + ": " + failure_detail(failure))
    return primary


def retain_cleanup_failure(primary, cleanup_callback, cleanup_failure, note):
    """Keep a retry callback and annotate its failure without masking primary."""
    try:
        primary.cleanup = cleanup_callback
    except BaseException:
        pass
    add_failure_note(primary, note + failure_summary(cleanup_failure))


def close_owned(owned, label, primary):
    """Close every non-None owned resource; report cleanup failures last.

    The first cleanup failure is annotated with later ones. It is attached to
    ``primary`` when a failure is already in flight, otherwise it is raised.
    """
    cleanup_error = None
    for resource in owned:
        if resource is None:
            continue
        try:
            resource.close()
        except BaseException as cleanup:
            if cleanup_error is None:
                cleanup_error = cleanup
            else:
                add_failure_note(
                    cleanup_error,
                    "additional "
                    + label
                    + " cleanup failed: "
                    + failure_summary(cleanup),
                )
    if cleanup_error is not None:
        if primary is None:
            raise cleanup_error
        add_failure_note(
            primary, label + " cleanup failed: " + failure_summary(cleanup_error)
        )


def clear_failure_tracebacks(failure):
    """Release frame locals throughout an exception cause/context chain.

    Some bounded expert paths retain exception objects for diagnostics after a
    failed transaction. Clearing every linked traceback releases large tensor
    and scratch-buffer locals without replacing the original failure.
    """
    pending, seen = [failure], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        pending.extend(
            error
            for error in (current.__cause__, current.__context__)
            if error is not None
        )
        traceback.clear_frames(current.__traceback__)
        current.__traceback__ = None
        current.__cause__ = None
        current.__context__ = None
