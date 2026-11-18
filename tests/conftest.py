from __future__ import annotations

import secrets
import socket

import pytest

from preflight.paths import RELATE_BIN, TOOLGRAPH_BIN


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def password() -> str:
    return secrets.token_urlsafe(24)


@pytest.fixture
def ports() -> tuple[int, int]:
    return free_port(), free_port()


def pytest_collection_modifyitems(config, items):
    missing = []
    if not RELATE_BIN.is_file():
        missing.append("Relate binary (scripts/install-relate.sh)")
    if not TOOLGRAPH_BIN.is_file():
        missing.append("toolgraph env (uv sync --frozen --project envs/toolgraph)")
    if not missing:
        return
    skip = pytest.mark.skip(reason="needs " + " and ".join(missing))
    for item in items:
        if "relate" in item.keywords:
            item.add_marker(skip)
