from __future__ import annotations

import os
import stat

import pytest

from preflight.auth import AuthFileError, ensure_password


def test_created_0600_and_stable(tmp_path):
    path = tmp_path / "state" / "auth"
    first = ensure_password(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert ensure_password(path) == first
    assert path.read_bytes() == (first + "\n").encode()


def test_loose_permissions_are_tightened(tmp_path):
    path = tmp_path / "auth"
    ensure_password(path)
    os.chmod(path, 0o644)
    ensure_password(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_foreign_content_is_refused(tmp_path):
    path = tmp_path / "auth"
    path.write_text("neo4j:short\n")
    os.chmod(path, 0o600)
    with pytest.raises(AuthFileError):
        ensure_password(path)
