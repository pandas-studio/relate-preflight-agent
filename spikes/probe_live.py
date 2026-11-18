"""Probe: one live ChatAnthropic turn with a bound tool (needs an API key).

Runs only when the repository's .env holds ANTHROPIC_API_KEY; otherwise it
prints "skipped: no key" and exits 0, so this file never spends money by
accident. Model ``claude-opus-5-5``: forced tool_choice ("any"/"tool") returns
400 on this model, so the tool is bound with the default "auto" and the prompt
names it. Server-side refusal fallback is on (beta
server-side-fallback-2026-07-01, fallbacks "default").

Checked by value: the response model id, and a single tool call to
``archive_files`` with ``{"item_id": "scratch-1"}``.

Run: .venv/bin/python -I spikes/probe_live.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from preflight.paths import REPO

MODEL = "claude-opus-5-5"
_KEY = re.compile(r"[A-Za-z0-9_-]{20,}")


def read_key(env: Path = REPO / ".env") -> str | None:
    if not env.is_file():
        return None
    for line in env.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "ANTHROPIC_API_KEY":
            value = value.strip().strip("'\"").strip()
            if not _KEY.fullmatch(value):
                # Never echo the value: a malformed key can end up in an exception message.
                sys.exit("ANTHROPIC_API_KEY in .env is not a single token of [A-Za-z0-9_-]")
            return value
    return None


def main() -> None:
    api_key = read_key()
    if api_key is None:
        print("skipped: no key (put ANTHROPIC_API_KEY in .env to run this probe)")
        return

    from langchain_anthropic import ChatAnthropic
    from langchain_core.tools import tool

    @tool
    def archive_files(item_id: str) -> str:
        """Move stale files into the archive instead of deleting them."""
        return f"received archive_files item_id={item_id}"

    model = ChatAnthropic(
        model=MODEL,
        api_key=api_key,
        max_tokens=4096,
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
    ).bind_tools([archive_files])
    try:
        reply = model.invoke(
            "Archive the stale file with id scratch-1 using the archive_files tool."
        )
    except Exception as exc:  # report the class only; messages can carry request headers
        print(f"RESULT: FAIL ({type(exc).__name__})")
        sys.exit(1)
    served = reply.response_metadata.get("model")
    calls = [{"name": c["name"], "args": c["args"]} for c in reply.tool_calls]
    print(f"model: {served}")
    print(f"stop_reason: {reply.response_metadata.get('stop_reason')}")
    print(f"tool_calls: {json.dumps(calls)}")
    ok = served == MODEL and calls == [{"name": "archive_files", "args": {"item_id": "scratch-1"}}]
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
