"""Project keys for records whose tables have no owner column, and who an event is recorded for."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any, Callable, Iterator


# The account whose request or job is running ("" in single-user mode and for system work).
_ACTING_ACCOUNT: ContextVar[str] = ContextVar("acting_account", default="")


ACCOUNT_SPACE_SEPARATOR = "\x1f"


def account_project(project: str, owner: str) -> str:
    """Return the storage project for one account, or the public project in single-user mode."""
    return f"{project}{ACCOUNT_SPACE_SEPARATOR}{owner}" if owner else project


def current_account() -> str:
    return _ACTING_ACCOUNT.get()


def set_acting_account(account: str) -> None:
    _ACTING_ACCOUNT.set(account)


@contextmanager
def acting_account(account: str) -> Iterator[None]:
    token = _ACTING_ACCOUNT.set(account)
    try:
        yield
    finally:
        _ACTING_ACCOUNT.reset(token)


def carry_account(work: Callable[..., Any]) -> Callable[..., Any]:
    """*work* for another thread, still recorded for the account that started it."""
    account = current_account()

    def run(*args: Any, **kwargs: Any) -> Any:
        with acting_account(account):
            return work(*args, **kwargs)

    return run


def attributed(event: Any) -> Any:
    """A context or audit event naming the acting account, unless it already names an owner."""
    account = current_account()
    if not account or event.metadata.get("owner"):
        return event
    return replace(event, metadata={**event.metadata, "owner": account})
