"""Start-up adjustments for Python inside the preview container (compatibility only).

Installed as ``sitecustomize.py`` in the runtime *copy*. Nothing here is a security
control: Windows enforces the container whether or not a program loads this.

* A container may create named pipes only below ``LOCAL``.
* A container may not open ``NUL``; an empty temporary file stands in for it.
* Folders created with mode 0o700 would shut out the container that made them.
"""

import os
import subprocess
import tempfile

_PLAIN = (chr(92) * 2) + "." + chr(92) + "pipe" + chr(92)
_LOCAL = _PLAIN + "LOCAL" + chr(92)


def _install() -> None:
    import multiprocessing.connection as connection

    mktemp, address = tempfile.mktemp, connection.arbitrary_address
    tempfile.mktemp = lambda suffix="", prefix="tmp", dir=None: mktemp(
        suffix, prefix.replace(_PLAIN, _LOCAL), dir
    )
    connection.arbitrary_address = lambda family: address(family).replace(
        _PLAIN, _LOCAL
    )

    handles = subprocess.Popen._get_handles

    def get_handles(self, stdin, stdout, stderr):
        opened = []

        def spare(value):
            if value != subprocess.DEVNULL:
                return value
            file = tempfile.TemporaryFile(mode="w+b")
            opened.append(file)
            return file.fileno()

        try:
            return handles(self, spare(stdin), spare(stdout), spare(stderr))
        finally:
            for file in opened:
                file.close()

    subprocess.Popen._get_handles = get_handles

    mkdir = os.mkdir

    def shared_mkdir(path, mode=0o777, *, dir_fd=None):
        return mkdir(path, 0o777 if mode == 0o700 else mode, dir_fd=dir_fd)

    os.mkdir = shared_mkdir


if os.name == "nt":
    _install()
