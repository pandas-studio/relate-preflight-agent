"""The database password, kept in ``.relate/auth`` (one line, mode 0600).

Relate can generate its own credential, but it prints it at startup, so the
password is generated here and passed to the server as ``RELATE_AUTH`` in the
environment, never on the command line.
"""

from __future__ import annotations

import os
import re
import secrets
import stat
import sys
from pathlib import Path

from preflight.paths import AUTH_FILE

_PASSWORD = re.compile(r"[A-Za-z0-9_-]{16,}")


class AuthFileError(RuntimeError):
    pass


def ensure_password(path: Path = AUTH_FILE) -> str:
    """Return the password in ``path``, creating it (0600) on first use."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return read_password(path)
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        fh.write(secrets.token_urlsafe(24) + "\n")
    return read_password(path)


def read_password(path: Path = AUTH_FILE) -> str:
    if os.name != "nt" and stat.S_IMODE(path.stat().st_mode) != 0o600:
        os.chmod(path, 0o600)
    value = path.read_text(encoding="ascii").strip()
    if not _PASSWORD.fullmatch(value):
        raise AuthFileError(
            f"{path} does not hold a generated password; delete it to generate a new one"
        )
    return value


if __name__ == "__main__":
    if sys.argv[1:] != ["ensure"]:
        sys.exit("usage: python -m preflight.auth ensure")
    ensure_password()
    print(f"password ready in {AUTH_FILE.relative_to(AUTH_FILE.parent.parent)}")
