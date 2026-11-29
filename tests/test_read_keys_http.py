"""A read key's scope reaches the tools through the real Streamable HTTP app.

Its own module: FastMCP's session manager can start only once per process, and this is the one
test that starts it.
"""
from __future__ import annotations

import hashlib
import json

from starlette.testclient import TestClient

import alexandria.server as srv
from alexandria.config import ReadKey

READER = "reader-token"


def _rpc(client, headers, method, params, rid):
    r = client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
    assert r.status_code == 200, r.text
    if r.headers.get("content-type", "").startswith("text/event-stream"):
        data = [line[5:].strip() for line in r.text.splitlines() if line.startswith("data:")]
        return r, json.loads(data[-1])
    return r, r.json()


def test_a_read_keys_scope_reaches_the_tools_over_http(cfg, conn, monkeypatch, fake_embed):
    monkeypatch.setattr(srv, "_get", lambda: (cfg, conn))
    inside = srv.store_document_tool("# Inside\n\nstate souping", "in.md", category="research", tags=["ai"])
    srv.store_document_tool("# Outside\n\nstate souping", "out.md", category="personal", tags=["ai"])
    keys = (ReadKey(name="research-agent", sha256=hashlib.sha256(READER.encode()).hexdigest(),
                    categories=("research",), deny_tags=()),)
    app = srv.build_http_app(auth_token="full", no_auth=False, allowed_hosts=("testserver",), read_keys=keys)
    headers = {"Authorization": f"Bearer {READER}", "Accept": "application/json, text/event-stream"}
    with TestClient(app) as client:
        r, _ = _rpc(client, headers, "initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"},
        }, 1)
        session = r.headers.get("mcp-session-id")
        if session:
            headers["mcp-session-id"] = session
        client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        _, listed = _rpc(client, headers, "tools/call", {
            "name": "list_documents_tool", "arguments": {"limit": 50},
        }, 2)
        text = listed["result"]["content"][0]["text"]
        assert inside["doc_id"] in text
        assert "personal" not in text
        _, refused = _rpc(client, headers, "tools/call", {
            "name": "delete_document_tool", "arguments": {"doc_id": inside["doc_id"]},
        }, 3)
        assert refused["result"]["isError"] is True
        assert "this key can only read" in refused["result"]["content"][0]["text"]
