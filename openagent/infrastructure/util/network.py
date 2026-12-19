"""Shared network address helpers."""

from __future__ import annotations

import ipaddress


def is_loopback_host(
    host: str, *, allow_localhost_names: bool = False, strip_port: bool = False
) -> bool:
    """Return whether a bind target is restricted to this machine.

    ``allow_localhost_names`` also accepts ``*.localhost`` names and a trailing
    dot (used for mail hosts, where a local bridge may be named that way).
    ``strip_port`` accepts an HTTP ``Host`` header value such as
    ``localhost:8765`` or ``[::1]:8765``.
    """

    normalized = host.strip().lower()
    if strip_port:
        if normalized.startswith("["):
            closing = normalized.find("]")
            if closing == -1:
                return False
            rest = normalized[closing + 1 :]
            if rest and not (rest.startswith(":") and rest[1:].isdigit()):
                return False
            normalized = normalized[: closing + 1]
        elif normalized.count(":") == 1:
            normalized, _, port = normalized.partition(":")
            if not port.isdigit():
                return False
    if allow_localhost_names:
        normalized = normalized.rstrip(".")
        if normalized.endswith(".localhost"):
            return True
    if normalized.startswith("[") or normalized.endswith("]"):
        if not (normalized.startswith("[") and normalized.endswith("]")):
            return False
        normalized = normalized[1:-1]
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _hop_address(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """One address from a peer or forwarding header entry, with any port removed."""

    text = value.strip().strip('"')
    if text.startswith("["):
        closing = text.find("]")
        if closing < 0:
            return None
        suffix = text[closing + 1 :]
        if suffix and not (suffix.startswith(":") and suffix[1:].isdigit()):
            return None
        text = text[1:closing]
    elif text.count(":") == 1:
        text, _, port = text.partition(":")
        if not port.isdigit():
            return None
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return None
    return getattr(address, "ipv4_mapped", None) or address


def _forwarded_for(element: str) -> str:
    for pair in element.split(";"):
        name, _, value = pair.partition("=")
        if name.strip().lower() == "for":
            return value
    return ""


def client_address(
    peer: str,
    x_forwarded_for: list[str],
    forwarded: list[str],
    trusted_proxies: tuple[str, ...],
) -> str:
    """Return who sent a request that may have passed through trusted reverse proxies.

    Forwarding headers count only when ``peer`` is inside ``trusted_proxies``
    (CIDR strings). The answer is the right-most hop that is not itself a
    trusted proxy, so entries a client wrote into the header are never reached.
    A chain that cannot be read, or two headers that disagree, give
    ``"unknown"``: never a local address.
    """

    networks = tuple(ipaddress.ip_network(entry) for entry in trusted_proxies)

    def trusted(address) -> bool:
        return address is not None and any(address in network for network in networks)

    if not trusted(_hop_address(peer)):
        return peer
    chains = []
    if x_forwarded_for:
        chains.append(",".join(x_forwarded_for).split(","))
    if forwarded:
        chains.append(
            [_forwarded_for(element) for element in ",".join(forwarded).split(",")]
        )
    clients = set()
    for chain in chains:
        for entry in reversed(chain):
            address = _hop_address(entry)
            if not trusted(address):
                break
        clients.add("unknown" if address is None else str(address))
    if not clients:
        return peer
    return clients.pop() if len(clients) == 1 else "unknown"
