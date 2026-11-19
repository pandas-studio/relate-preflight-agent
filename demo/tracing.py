"""Langfuse tracing for live runs only (plan B, section 6).

A live run (``--live``) is traced when ``.env`` holds all three of
``LANGFUSE_PUBLIC_KEY``, ``LANGFUSE_SECRET_KEY`` and ``LANGFUSE_BASE_URL``; with
none of them it runs untraced, and with only some it stops. The values go to
the ``Langfuse`` constructor, never into the process environment.

``.env`` is the only source, so a traced run refuses to start while any
``LANGFUSE_*`` or ``OTEL_*`` variable is set in the process environment (the
message names them, never their values): those are the two namespaces the
SDK and the OpenTelemetry SDK under it read, and settings there can switch
tracing off (``OTEL_SDK_DISABLED``, ``OTEL_TRACES_SAMPLER=always_off``) or send
it elsewhere. Measured on langfuse 5.2.0 against a local server
(``tests/test_tracing.py``): constructor arguments do outrank the shell's
endpoint and keys, and the ``CallbackHandler`` made with the same public key
exports through that client's resources; but the SDK still reads its other
controls from the environment, and ``LANGFUSE_TRACING_ENABLED=false`` is ANDed
with the constructor's ``tracing_enabled`` (``client.py:358``), so a shell
setting could silently switch tracing off or change where and how it exports.
After construction the client must report tracing enabled. Nothing here checks
that spans reached the server; the live run's check is the trace in Langfuse.

``auth_check`` runs before anything else in the live run. On langfuse 5.2.0
it raises on a refused key (``UnauthorizedError``), an unreachable endpoint
(``ConnectError``) or a malformed answer (measured), and by its source returns
False only for a client missing its API attribute; anything but True stops the
run (a wrong key would otherwise trace nothing, silently).

A replay never reaches this module's ``open_tracing``, and nothing here imports
``langfuse`` at module level, so a replay never loads it.

What a trace carries: the system prompt, the tasks, every model turn, and each
tool call's name, arguments and result as it passes the ``ToolNode`` or the
guarded node (state, refusal codes and evidence). The approval token is not in
it: the guarded node sends the token only in the fixture server's MCP ``_meta``
and keeps it out of the state.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from preflight.apikey import ENV_FILE, is_https_url, is_token, read_value

PUBLIC_KEY = "LANGFUSE_PUBLIC_KEY"
SECRET_KEY = "LANGFUSE_SECRET_KEY"
BASE_URL = "LANGFUSE_BASE_URL"
SHELL_PREFIXES = ("LANGFUSE_", "OTEL_")


@dataclass(frozen=True)
class Settings:
    public_key: str
    secret_key: str
    base_url: str

    def __repr__(self) -> str:  # no value, in case it is printed or logged
        return "Settings(<from .env>)"


def read_settings(env: Path = ENV_FILE) -> Settings | None:
    values = {
        PUBLIC_KEY: read_value(PUBLIC_KEY, is_token, env),
        SECRET_KEY: read_value(SECRET_KEY, is_token, env),
        BASE_URL: read_value(BASE_URL, is_https_url, env),
    }
    missing = [name for name, value in values.items() if value is None]
    if len(missing) == len(values):
        return None
    if missing:
        sys.exit(f"Langfuse tracing needs all three of its values in .env; missing {missing}")
    return Settings(values[PUBLIC_KEY], values[SECRET_KEY], values[BASE_URL])


class TracingError(RuntimeError):
    pass


class Tracing:
    """One Langfuse client and its LangChain callback handler for one live run."""

    def __init__(self, settings: Settings, **client_options):
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        self.client = Langfuse(
            public_key=settings.public_key,
            secret_key=settings.secret_key,
            base_url=settings.base_url,
            tracing_enabled=True,
            sample_rate=1.0,
            **client_options,
        )
        if getattr(self.client, "_tracing_enabled", None) is not True:
            self.client.shutdown()
            raise TracingError("the Langfuse client came up with tracing disabled")
        try:
            ok = self.client.auth_check()
        except Exception as exc:  # the SDK raises on a refused key or an unreachable host
            self.client.shutdown()
            raise TracingError(f"Langfuse auth check failed: {type(exc).__name__}") from None
        if ok is not True:
            self.client.shutdown()
            raise TracingError("Langfuse auth check failed")
        self.handler = CallbackHandler(public_key=settings.public_key)

    def config(self, base: dict, session_id: str) -> dict:
        return traced_config(base, self.handler, session_id)

    def shutdown(self) -> None:
        self.client.shutdown()  # flushes what is still queued


def traced_config(base: dict, handler, session_id: str) -> dict:
    """``base`` (thread id, recursion limit) with the handler and the Langfuse session added."""
    out = dict(base)
    out["callbacks"] = [*base.get("callbacks", []), handler]
    out["metadata"] = {**base.get("metadata", {}), "langfuse_session_id": session_id}
    return out


def open_tracing(
    env: Path = ENV_FILE, environ: dict[str, str] | None = None, **client_options
) -> Tracing | None:
    """Tracing for a live run, or None when ``.env`` has no Langfuse values.

    Refuses while ``environ`` (default: this process's) sets any ``LANGFUSE_*``
    or ``OTEL_*``, and, for a plain-``http`` (loopback) base URL, while any
    proxy is configured (``http_proxies``): the SDK's clients would send the
    Basic credentials to the proxy in the clear. With the default ``environ``
    the system's proxy settings count too (``urllib.request.getproxies``).
    """
    settings = read_settings(env)
    if settings is None:
        return None
    current = os.environ if environ is None else environ
    shell = sorted(k for k in current if k.startswith(SHELL_PREFIXES))
    if shell:
        raise TracingError(
            f"unset {shell} in the shell: Langfuse tracing takes its settings from .env only"
        )
    if urlsplit(settings.base_url).scheme == "http":
        proxies = http_proxies(current, system=environ is None)
        if proxies:
            raise TracingError(
                f"LANGFUSE_BASE_URL is plain http and a proxy is configured ({proxies}); "
                "unset it, or use https"
            )
    return Tracing(settings, **client_options)


def http_proxies(environ: dict[str, str], system: bool = False) -> list[str]:
    """Every proxy setting a client could pick up: each env variable whose name contains
    ``proxy`` in any case (``NO_PROXY`` excepted; this covers requests' per-host keys such
    as ``http://localhost_proxy``), and any system proxy setting at all."""
    found = sorted(
        k
        for k, v in environ.items()
        if "proxy" in k.lower() and k.lower() != "no_proxy" and v.strip()
    )
    if system:
        import urllib.request

        if urllib.request.getproxies():
            found.append("system proxy settings")
    return found
