"""Safe provider metadata formatting."""


def _public_base_url(url: object) -> str:
    """Return a provider URL safe to echo in metadata: no userinfo, query or fragment."""
    text = str(url or "")
    try:
        from urllib.parse import urlsplit, urlunsplit

        parts = urlsplit(text)
        if not parts.scheme or not parts.hostname:
            return ""
        host = parts.hostname
        if ":" in host:
            host = f"[{host}]"
        netloc = host + (f":{parts.port}" if parts.port else "")
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except ValueError:
        return ""
