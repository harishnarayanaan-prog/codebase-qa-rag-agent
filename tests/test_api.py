"""Tests for the optional FastAPI wrapper and Vite-only CORS policy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from codeqa import __version__
from codeqa.api import app


@dataclass
class _ASGIResponse:
    status_code: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> dict:
        return json.loads(self.body.decode("utf-8"))


def _request(
    method: str,
    path: str,
    *,
    json_body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> _ASGIResponse:
    """Invoke the ASGI FastAPI app directly in-process without opening sockets."""
    raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    req_headers: list[tuple[bytes, bytes]] = []
    if json_body is not None:
        req_headers.append((b"content-type", b"application/json"))
        req_headers.append((b"content-length", str(len(raw_body)).encode("ascii")))
    for k, v in (headers or {}).items():
        req_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": req_headers,
        "scheme": "http",
        "server": ("testserver", 80),
    }

    sent_once = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict:
        nonlocal sent_once
        if not sent_once:
            sent_once = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            resp_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    coro = app(scope, receive, send)
    try:
        while True:
            coro.send(None)
    except StopIteration:
        pass

    return _ASGIResponse(status_code=status_code, headers=resp_headers, body=b"".join(chunks))


def test_health_endpoint() -> None:
    resp = _request("GET", "/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "version": __version__}


def test_cors_allows_local_vite_and_rejects_unknown_origin() -> None:
    ok_resp = _request(
        "OPTIONS",
        "/api/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert ok_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

    blocked_resp = _request(
        "OPTIONS",
        "/api/health",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in blocked_resp.headers


def test_index_and_ask_endpoints(tmp_path: Path) -> None:
    repo = tmp_path / "api_repo"
    repo.mkdir()
    (repo / "service.py").write_text(
        'def compute_tax(amount: float) -> float:\n'
        '    """Compute 10 percent tax."""\n'
        '    return amount * 0.10\n',
        encoding="utf-8",
    )

    missing_idx = _request(
        "POST",
        "/api/ask",
        json_body={"path": str(repo), "question": "where is compute_tax defined"},
    )
    assert missing_idx.status_code == 404

    idx_resp = _request("POST", "/api/index", json_body={"path": str(repo)})
    assert idx_resp.status_code == 200
    body = idx_resp.json()
    assert body["added"] == 1
    assert body["total_files"] == 1

    ask_resp = _request(
        "POST",
        "/api/ask",
        json_body={"path": str(repo), "question": "where is compute_tax defined"},
    )
    assert ask_resp.status_code == 200
    ans = ask_resp.json()
    assert ans["found"] is True
    assert ans["provider_label"] == "extractive, no LLM"
    assert ans["citations"][0]["file_path"] == "service.py"


def test_api_error_status_codes(tmp_path: Path) -> None:
    bad_dir = tmp_path / "does_not_exist"
    r1 = _request("POST", "/api/index", json_body={"path": str(bad_dir)})
    r2 = _request("POST", "/api/ask", json_body={"path": str(bad_dir), "question": "x"})
    r3 = _request("POST", "/api/ask", json_body={"path": str(tmp_path), "question": "   "})
    assert r1.status_code == 404
    assert r2.status_code == 404
    assert r3.status_code == 400
