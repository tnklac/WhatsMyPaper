"""Minimal client for the Official Kaggle MCP endpoint."""

import json
import os
import ssl
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

KAGGLE_MCP_URL = "https://www.kaggle.com/mcp"


class KaggleMCPError(RuntimeError):
    """Raised when a Kaggle MCP request fails or is misconfigured."""


def _ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    system_ca = Path("/etc/ssl/certs/ca-certificates.crt")
    if not os.getenv("SSL_CERT_FILE") and system_ca.is_file():
        context.load_verify_locations(cafile=str(system_ca))
    return context


def resolve_token(token: str | None = None) -> str:
    """Resolve a Kaggle API token from argument, KAGGLE_API_TOKEN, or KAGGLE_API_KEY."""
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    for candidate in (token, os.getenv("KAGGLE_API_TOKEN"), os.getenv("KAGGLE_API_KEY")):
        if candidate and candidate.strip():
            return candidate.strip()
    raise KaggleMCPError(
        "Kaggle API token not found. Set KAGGLE_API_TOKEN or KAGGLE_API_KEY, or pass --kaggle-token."
    )


def _parse_sse_json(body: str) -> dict:
    for line in body.splitlines():
        if line.startswith("data:"):
            payload = line[len("data:"):].strip()
            if payload:
                return json.loads(payload)
    stripped = body.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    raise KaggleMCPError("Unexpected Kaggle MCP response format (missing SSE data payload).")


def call_tool(name: str, request: dict, token: str | None = None, *, timeout: int = 60) -> dict:
    """Invoke a Kaggle MCP tool via JSON-RPC 2.0 over HTTPS."""
    resolved = resolve_token(token)
    body = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": {"request": request}},
    }).encode("utf-8")
    req = Request(
        KAGGLE_MCP_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {resolved}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
    )
    try:
        with urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        raise KaggleMCPError(f"Kaggle MCP HTTP {exc.code} calling {name}.") from None
    except (URLError, TimeoutError) as exc:
        reason = getattr(exc, "reason", exc)
        raise KaggleMCPError(f"Kaggle MCP connection error calling {name}: {reason}") from None

    payload = _parse_sse_json(raw)
    if "error" in payload and payload["error"] is not None:
        err = payload["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        raise KaggleMCPError(f"Kaggle MCP JSON-RPC error calling {name}: {msg}")

    result = payload.get("result") or {}
    content = result.get("content") or []
    text = content[0].get("text", "") if content and isinstance(content[0], dict) else ""
    if result.get("isError"):
        raise KaggleMCPError(f"Kaggle MCP tool {name} returned error: {text or 'unknown error'}")
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"text": text}


def save_notebook(
    slug: str,
    title: str,
    text: str,
    *,
    language: str = "python",
    kernel_type: str = "script",
    is_private: bool = True,
    enable_gpu: bool = True,
    enable_internet: bool = True,
    machine_shape: str = "NvidiaTeslaT4",
    execution_type: str = "SaveAndRunAll",
    session_timeout_seconds: int | None = None,
    token: str | None = None,
) -> dict:
    """Save and optionally execute a Kaggle notebook/script."""
    request: dict = {
        "slugNullable": slug,
        "newTitleNullable": title,
        "textNullable": text,
        "languageNullable": language,
        "kernelTypeNullable": kernel_type,
        "isPrivateNullable": is_private,
        "enableGpuNullable": enable_gpu,
        "enableInternetNullable": enable_internet,
        "machineShapeNullable": machine_shape,
        "kernelExecutionTypeNullable": execution_type,
    }
    if session_timeout_seconds is not None:
        request["sessionTimeoutSecondsNullable"] = session_timeout_seconds
    return call_tool("save_notebook", request, token=token)


def session_status(
    user: str,
    slug: str,
    *,
    version_label: str | None = None,
    token: str | None = None,
) -> dict:
    """Fetch the current session status for a Kaggle kernel."""
    request: dict = {"userName": user, "kernelSlug": slug}
    if version_label is not None:
        request["versionLabelNullable"] = str(version_label)
    return call_tool(
        "get_notebook_session_status",
        request,
        token=token,
    )


def session_output(
    user: str,
    slug: str,
    *,
    version_label: str | None = None,
    token: str | None = None,
) -> dict:
    """List output files and log text for a Kaggle kernel session."""
    request: dict = {"userName": user, "kernelSlug": slug}
    if version_label is not None:
        request["versionLabelNullable"] = str(version_label)
    return call_tool(
        "list_notebook_session_output",
        request,
        token=token,
    )


def cancel_session(session_id: int, *, token: str | None = None) -> dict:
    """Cancel a running Kaggle kernel session."""
    return call_tool("cancel_notebook_session", {"kernelSessionId": session_id}, token=token)


def download(url: str, dest: Path | str, *, timeout: int = 120) -> Path:
    """Download a signed Kaggle output URL to a local file path."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, method="GET")
    try:
        with urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            dest_path.write_bytes(resp.read())
    except HTTPError as exc:
        raise KaggleMCPError(f"Failed to download output file (HTTP {exc.code}).") from None
    except (URLError, TimeoutError) as exc:
        reason = getattr(exc, "reason", exc)
        raise KaggleMCPError(f"Failed to download output file: {reason}") from None
    return dest_path
