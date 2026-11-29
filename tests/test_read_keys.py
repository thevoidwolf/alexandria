"""Read keys: bearers limited to some categories, without some tags, to four read tools, on /mcp only."""
from __future__ import annotations

import asyncio
import hashlib

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import alexandria.server as srv
from alexandria.config import ReadKey, load as load_config
from alexandria.scope import Scope, current_scope

FULL = "full-token"
READER = "reader-token"


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@pytest.fixture
def corpus(cfg, conn, monkeypatch, fake_embed):
    """Four documents: one in scope, one with a denied tag (in another case), one in another
    category, and one with no category. Returns their ids by name."""
    monkeypatch.setattr(srv, "_get", lambda: (cfg, conn))
    docs = {
        "inside": ("# Mamba notes\n\nstate souping and memory", "inside.md", "research", ["ai"]),
        "denied": ("# Mamba health\n\nstate souping private", "denied.md", "research", ["Health"]),
        "elsewhere": ("# Mamba personal\n\nstate souping elsewhere", "elsewhere.md", "personal", ["ai"]),
        "loose": ("# Mamba loose\n\nstate souping uncategorised", "loose.md", None, []),
    }
    ids = {}
    for name, (content, filename, category, tags) in docs.items():
        result = srv.store_document_tool(content, filename, category=category, tags=tags)
        ids[name] = result["doc_id"]
    return ids


@pytest.fixture
def scoped():
    token = current_scope.set(Scope(categories=frozenset({"research"}), deny_tags=frozenset({"health"})))
    yield
    current_scope.reset(token)


def test_read_keys_load_from_config(home, monkeypatch):
    (home / "config.toml").write_text(
        "[[network.read_keys]]\n"
        f'name = "research-agent"\nsha256 = "{_sha(READER)}"\n'
        'categories = ["research"]\ndeny_tags = ["Health", "work"]\n'
    )
    monkeypatch.setenv("ALEXANDRIA_HOME", str(home))
    cfg = load_config()
    assert cfg.network.read_keys == (
        ReadKey(name="research-agent", sha256=_sha(READER), categories=("research",), deny_tags=("Health", "work")),
    )


@pytest.mark.parametrize(
    "body",
    [
        'name = "research-agent"\nsha256 = "abc"\ncategories = ["research"]\n',
        f'name = "research-agent"\nsha256 = "{_sha(READER)}"\ncategories = []\n',
    ],
)
def test_a_bad_read_key_fails_at_startup(home, monkeypatch, body):
    (home / "config.toml").write_text(f"[[network.read_keys]]\n{body}")
    monkeypatch.setenv("ALEXANDRIA_HOME", str(home))
    with pytest.raises(ValueError, match="read_keys"):
        load_config()


def test_a_duplicate_read_key_name_fails_at_startup(home, monkeypatch):
    key = f'[[network.read_keys]]\nname = "research-agent"\nsha256 = "{_sha(READER)}"\ncategories = ["research"]\n'
    (home / "config.toml").write_text(key + key)
    monkeypatch.setenv("ALEXANDRIA_HOME", str(home))
    with pytest.raises(ValueError, match="read_keys"):
        load_config()


def test_a_read_key_sees_only_its_categories(corpus, scoped):
    hits = srv.search_tool("state souping", mode="fts", limit=20)
    assert {h["doc_id"] for h in hits} == {corpus["inside"]}
    listed = srv.list_documents_tool(limit=50)
    assert [d["id"] for d in listed] == [corpus["inside"]]
    assert srv.get_document_tool(corpus["inside"])["id"] == corpus["inside"]
    assert srv.get_document_tool(corpus["elsewhere"]) is None
    # A caller's own filter still applies inside the scope.
    assert srv.list_documents_tool(category="personal") == []


def test_a_read_key_never_sees_a_denied_tag(corpus, scoped):
    # Stored as "Health"; denied as "health": matched without regard to case.
    assert corpus["denied"] not in {h["doc_id"] for h in srv.search_tool("health", mode="fts")}
    assert corpus["denied"] not in [d["id"] for d in srv.list_documents_tool(limit=50)]
    assert srv.get_document_tool(corpus["denied"]) is None


def test_a_document_with_no_category_is_out_of_scope(corpus, scoped):
    assert srv.get_document_tool(corpus["loose"]) is None
    assert corpus["loose"] not in {h["doc_id"] for h in srv.search_tool("uncategorised", mode="fts")}


def test_catalog_counts_only_what_the_key_sees(corpus, scoped):
    catalog = srv.get_catalog_tool()
    assert catalog["total_docs"] == 1
    assert catalog["categories"] == [{"name": "research", "count": 1}]
    assert {t["name"] for t in catalog["tags"]} == {"ai"}


def test_the_full_token_is_unchanged(corpus):
    assert len(srv.list_documents_tool(limit=50)) == 4
    assert srv.get_catalog_tool()["total_docs"] == 4


@pytest.mark.parametrize(
    "tool,args",
    [
        ("store_document_tool", {"content": "x", "filename": "x.md"}),
        ("get_original_tool", {"doc_id": "x"}),
        ("export_anchors_tool", {}),
        ("suggest_metadata_tool", {"doc_id": "x"}),
        ("delete_document_tool", {"doc_id": "x"}),
    ],
)
def test_a_read_key_cannot_write_or_use_other_tools(corpus, conn, scoped, tool, args):
    before = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    with pytest.raises(Exception, match="this key can only read"):
        asyncio.run(srv.mcp.call_tool(tool, args))
    assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == before


def _stub() -> Starlette:
    async def ok(request):
        scope = getattr(request.state, "alexandria_scope", None)
        return JSONResponse({"path": request.url.path, "scoped": scope is not None})

    return Starlette(routes=[
        Route("/mcp", ok, methods=["POST"]),
        Route("/api/documents", ok, methods=["GET"]),
        Route("/files/{doc_id}", ok, methods=["GET"]),
        Route("/", ok, methods=["GET"]),
    ])


@pytest.fixture
def client():
    keys = (ReadKey(name="research-agent", sha256=_sha(READER), categories=("research",), deny_tags=()),)
    app = srv.build_http_app(auth_token=FULL, no_auth=False, inner=_stub(), read_keys=keys)
    with TestClient(app) as c:
        yield c


def test_a_read_key_is_refused_off_mcp(client):
    reader = {"Authorization": f"Bearer {READER}"}
    ok = client.post("/mcp", json={}, headers=reader)
    assert ok.status_code == 200 and ok.json()["scoped"] is True
    for path in ("/api/documents", "/files/x", "/"):
        r = client.get(path, headers=reader, follow_redirects=False)
        assert r.status_code == 403, path
        assert r.json() == {"error": "this key only reads through /mcp"}


def test_the_full_token_is_unscoped_and_a_wrong_one_refused(client):
    full = client.post("/mcp", json={}, headers={"Authorization": f"Bearer {FULL}"})
    assert full.status_code == 200 and full.json()["scoped"] is False
    assert client.get("/api/documents", headers={"Authorization": f"Bearer {FULL}"}).status_code == 200
    assert client.post("/mcp", json={}, headers={"Authorization": "Bearer nope"}).status_code == 401


@pytest.mark.parametrize(
    "extra",
    [
        'denied_tags = ["health"]\n',            # a misspelt key would drop the tag fence without a word
        'categories = "research"\n',             # a string, not a list, would become single letters
        'deny_tags = "health"\n',
    ],
)
def test_a_read_key_with_a_mistake_fails_at_startup(home, monkeypatch, extra):
    base = {"name": '"research-agent"', "sha256": f'"{_sha(READER)}"', "categories": '["research"]'}
    key = "[[network.read_keys]]\n" + "".join(
        f"{k} = {v}\n" for k, v in base.items() if not extra.startswith(f"{k} ")
    ) + extra
    (home / "config.toml").write_text(key)
    monkeypatch.setenv("ALEXANDRIA_HOME", str(home))
    with pytest.raises(ValueError, match="read_keys"):
        load_config()
