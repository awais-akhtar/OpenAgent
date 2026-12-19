"""Block a CodeQ preview's outbound network by default; loopback stays open.

This is a guard inside the preview's own runtimes, not an operating-system
sandbox: Node and Python connections to anything but this computer are refused,
and proxy variables point other tools at a closed local port. A native program,
a runtime other than Node or Python, or code that deliberately works around the
guard can still reach the network; Windows offers no per-process block without
administrator rights.
"""

from __future__ import annotations

import os
from pathlib import Path

from openagent.infrastructure.util.files import is_link

BLOCKED_MESSAGE = "OpenAgent preview: outbound network access is blocked"
# Nothing listens on the discard port, so a proxy-aware tool fails immediately.
_CLOSED_PROXY = "http://127.0.0.1:9"
_LOOPBACK_NAMES = "localhost,127.0.0.1,::1"

_NODE_GUARD = r"""'use strict';
const net = require('node:net');
const original = net.Socket.prototype.connect;
const loopback = host => !host || /^(localhost|.*\.localhost|127(\.\d{1,3}){3}|::1|::ffff:127(\.\d{1,3}){3}|0\.0\.0\.0|::)$/i.test(String(host));
net.Socket.prototype.connect = function guardedConnect(...args) {
  // net.connect passes its arguments already normalised, as one array.
  const first = Array.isArray(args[0]) ? args[0][0] : args[0];
  let host; let pipe = false;
  if (first !== null && typeof first === 'object') { host = first.host; pipe = Boolean(first.path); }
  else if (typeof first === 'string' && Number.isNaN(Number(first))) pipe = true;
  else host = typeof args[1] === 'string' ? args[1] : undefined;
  if (pipe || loopback(host)) return original.apply(this, args);
  const error = Object.assign(new Error('__MESSAGE__ (' + host + ')'), { code: 'ENETUNREACH' });
  process.nextTick(() => this.destroy(error));
  return this;
};
"""

_PYTHON_GUARD = '''"""Loaded by Python at start-up inside a CodeQ preview."""
import socket as _socket

_connect, _connect_ex, _sendto = _socket.socket.connect, _socket.socket.connect_ex, _socket.socket.sendto


def _check(sock, address):
    if sock.family not in (_socket.AF_INET, _socket.AF_INET6):
        return
    host = str(address[0]).lower()
    if host in ("", "localhost", "::1", "0.0.0.0", "::") or host.startswith(("127.", "::ffff:127.")):
        return
    raise OSError(f"__MESSAGE__ ({host})")


def connect(self, address):
    _check(self, address)
    return _connect(self, address)


def connect_ex(self, address):
    _check(self, address)
    return _connect_ex(self, address)


def sendto(self, data, *args):
    _check(self, args[-1])
    return _sendto(self, data, *args)


_socket.socket.connect, _socket.socket.connect_ex, _socket.socket.sendto = connect, connect_ex, sendto
'''


def guard_environment(directory: Path) -> dict[str, str]:
    """Write the guard files under ``directory`` and return the variables that load them."""
    if is_link(directory):
        raise PermissionError("preview guard directory is linked")
    directory.mkdir(parents=True, exist_ok=True)
    node = directory / "guard.cjs"
    python = directory / "sitecustomize.py"
    if is_link(node) or is_link(python):
        raise PermissionError("preview guard file is linked")
    node.write_text(
        _NODE_GUARD.replace("__MESSAGE__", BLOCKED_MESSAGE), encoding="utf-8"
    )
    python.write_text(
        _PYTHON_GUARD.replace("__MESSAGE__", BLOCKED_MESSAGE), encoding="utf-8"
    )
    # NODE_OPTIONS treats a backslash inside quotes as an escape.
    node_path = str(node).replace(os.sep, "/")
    return {
        "NODE_OPTIONS": f'--require "{node_path}"',
        "PYTHONPATH": str(directory),
        "HTTP_PROXY": _CLOSED_PROXY,
        "HTTPS_PROXY": _CLOSED_PROXY,
        "ALL_PROXY": _CLOSED_PROXY,
        "NO_PROXY": _LOOPBACK_NAMES,
    }
