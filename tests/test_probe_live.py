"""spikes/probe_live.py never spends money or echoes a key it cannot use."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "probe_live", Path(__file__).resolve().parent.parent / "spikes" / "probe_live.py"
)
probe_live = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe_live)


def test_no_env_file_means_no_key(tmp_path):
    assert probe_live.read_key(tmp_path / ".env") is None


def test_well_formed_key_is_returned(tmp_path):
    env = tmp_path / ".env"
    env.write_text('ANTHROPIC_API_KEY="sk-ant-api03-abcdefghijklmnopqrstuvwxyz_0123"\n')
    assert probe_live.read_key(env) == "sk-ant-api03-abcdefghijklmnopqrstuvwxyz_0123"


@pytest.mark.parametrize(
    "line",
    [
        'ANTHROPIC_API_KEY=" sk-ant-SECRETSECRETSECRET01 x"',
        "ANTHROPIC_API_KEY=",
        "ANTHROPIC_API_KEY=short",
    ],
)
def test_malformed_key_exits_without_echoing_it(tmp_path, line):
    env = tmp_path / ".env"
    env.write_text(line + "\n")
    with pytest.raises(SystemExit) as exc:
        probe_live.read_key(env)
    assert "SECRET" not in str(exc.value)


def test_each_key_is_read_by_its_own_name(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "ANTHROPIC_API_KEY=sk-ant-api03-abcdefghijklmnopqrstuvwxyz\n"
        "OPENAI_API_KEY=sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123\n"
    )
    assert probe_live.read_key(env) == "sk-ant-api03-abcdefghijklmnopqrstuvwxyz"
    assert (
        probe_live.read_key(env, name="OPENAI_API_KEY") == "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123"
    )
    assert probe_live.read_key(env, name="LANGFUSE_SECRET_KEY") is None
    env.write_text('OPENAI_API_KEY="sk-SECRETSECRETSECRET01 x"\n')
    with pytest.raises(SystemExit) as exc:
        probe_live.read_key(env, name="OPENAI_API_KEY")
    assert "OPENAI_API_KEY" in str(exc.value) and "SECRET" not in str(exc.value)
