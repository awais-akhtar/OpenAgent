"""Shared safe attribute delegation for wrapped execution sessions."""


class BaseSessionDelegationMixin:
    """Delegate public session attributes while keeping wrapper internals private."""

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.base_session, name)


class CheckedSessionForwardingMixin(BaseSessionDelegationMixin):
    """Forward generation after the wrapper confirms its lifecycle is open."""

    def generate(self, *args, **kwargs):
        with self._lock:
            self._check_open()
        return self.base_session.generate(*args, **kwargs)

    def stream(self, *args, **kwargs):
        with self._lock:
            self._check_open()
        return self.base_session.stream(*args, **kwargs)
