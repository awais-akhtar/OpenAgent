"""CodeQ sandbox: workspace snapshots and commands, and the preview account that runs untrusted code."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workspace import UNTRUSTED_REASON, SandboxManager, UntrustedFilesError

__all__ = ["UNTRUSTED_REASON", "SandboxManager", "UntrustedFilesError"]


def __getattr__(name: str):
    # Git helpers are also used by repository inspection, which workspace imports.
    if name in __all__:
        from . import workspace

        return getattr(workspace, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
