"""Failure-safe transfer of an owned raw descriptor to a Python stream."""

import os

from ..failure_reporting import add_failure_note, failure_detail


def close_after_failure(descriptor, primary, *, owner, retain_cleanup=False):
    """Close an owned descriptor without masking the operation's failure.

    ``retain_cleanup`` additionally leaves a retry callback on ``primary``.
    """
    try:
        os.close(descriptor)
    except BaseException as cleanup:
        if retain_cleanup:
            try:
                primary.cleanup = lambda: os.close(descriptor)
            except BaseException:
                pass
        add_failure_note(
            primary, owner + " descriptor cleanup failed: " + failure_detail(cleanup)
        )


def fdopen_owned(descriptor, *args, owner="file", retain_cleanup=False, **kwargs):
    """Transfer descriptor ownership only when ``os.fdopen`` succeeds."""
    try:
        return os.fdopen(descriptor, *args, **kwargs)
    except BaseException as primary:
        close_after_failure(
            descriptor, primary, owner=owner, retain_cleanup=retain_cleanup
        )
        raise


__all__ = ["close_after_failure", "fdopen_owned"]
