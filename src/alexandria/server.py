"""MCP server (stdio or Streamable HTTP) exposing the Alexandria tools.

Concurrency: FastMCP calls sync tools directly on the event loop, which on the
HTTP transport would stall every other request (web UI, SSE, other MCP
sessions) while a tool waits on the DB lock or embeds a query. Tools are
therefore registered via ``_tool()``, which runs them on an anyio worker
thread. A single sqlite3 connection is opened with `check_same_thread=False`
and guarded by a lock; writes serialize behind it. This is appropriate for a
single-user local server.
"""
from __future__ import annotations

import functools
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from datetime import datetime, timezone

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from alexandria.scope import SCOPED_TOOLS, Scope, current_scope
from alexandria import anchors as _anchors
from alexandria.catalog import get_catalog, get_document, list_documents
from alexandria.classify import suggest_metadata, suggest_metadata_bulk
from alexandria.common import (
    anchor_payload,
    search_hit_payload,
    suggestion_payload,
)
from alexandria.config import Config, load as load_config
from alexandria.curate import (
    delete_category as _delete_category,
    delete_document as _delete_document,
    delete_tag as _delete_tag,
    rename_category as _rename_category,
    rename_tag as _rename_tag,
    update_document_metadata as _update_document_metadata,
)
from alexandria.db import connect
from alexandria.ingest import IngestResult, ingest_folder, ingest_url
from alexandria.ingest.fetch import Fetched
from alexandria.ingest.orchestrator import ingest_fetched
from alexandria.originals import (
    blob_path,
    filename_from_source,
    lookup_blob_for,
    mime_for,
)
from alexandria.search import search

_cfg: Config | None = None
_conn = None
_lock = threading.Lock()
_init_lock = threading.Lock()


def _get():
    """Lazily load config and open the shared connection, exactly once.

    Tools run on worker threads, so two first calls can race; without the
    lock each could open its own connection.
    """
    global _cfg, _conn
    if _conn is not None:
        return _cfg, _conn
    with _init_lock:
        if _cfg is None:
            _cfg = load_config()
        if _conn is None:
            _conn = connect(_cfg.db_path, _cfg.embeddings.dim)
    return _cfg, _conn


mcp = FastMCP("alexandria")


# Hints let MCP clients decide what needs user confirmation. Ingested text is
# untrusted and flows back to the agent, so anything that can lose data is
# marked destructive.
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
FETCHES_WEB_DESTRUCTIVE = ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, openWorldHint=True
)
DESTRUCTIVE = ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, openWorldHint=False
)


def _request_scope() -> Scope | None:
    """The read key scope the auth middleware put on this call's HTTP request, if any."""
    try:
        request = mcp.get_context().request_context.request
    except (LookupError, ValueError):
        return None  # not inside a request: stdio, tests, direct calls
    return getattr(getattr(request, "state", None), "alexandria_scope", None)


def _tool(annotations: ToolAnnotations):
    """Like ``@mcp.tool()``, but the tool body runs on a worker thread.

    The decorated name stays the plain sync function so it can still be
    called directly (tests, other modules); only the copy registered with
    FastMCP is the async thread-offloading wrapper.
    """
    def deco(fn):
        @functools.wraps(fn)
        async def runner(*args, **kwargs):
            # A read key's scope, from the request (HTTP) or already set (tests).
            scope = _request_scope() or current_scope.get()
            if scope is not None and fn.__name__ not in SCOPED_TOOLS:
                raise PermissionError("this key can only read")
            token = current_scope.set(scope)
            try:
                return await anyio.to_thread.run_sync(
                    functools.partial(fn, *args, **kwargs)
                )
            finally:
                current_scope.reset(token)

        mcp.tool(annotations=annotations)(runner)
        return fn

    return deco


@_tool(DESTRUCTIVE)
def ingest_folder_tool(
    path: str,
    recursive: bool = True,
    category: str | None = None,
    tags: list[str] | None = None,
    glob: str | None = None,
) -> dict[str, Any]:
    """Walk a folder and ingest all supported files (pdf, html, txt, md).

    A file already ingested from the same path whose content has changed
    updates its existing document in place (same ID, tags kept) and is
    reported under "updated".

    Only folders under ``[ingest] allowed_roots`` in the server's config.toml
    may be read; with none configured the tool refuses every path.

    Args:
        path: Absolute or ~-expanded folder path on the server.
        recursive: Descend into subdirectories.
        category: Optional category to apply to every new document.
        tags: Optional tags to apply to every new document.
        glob: Optional filename glob (e.g. "*.pdf"). Overrides the default extension filter.

    Returns:
        {"ingested": [doc_id...], "updated": [doc_id...], "duplicates": [doc_id...], "errors": [{path, reason}], "scanned": N}
    """
    cfg, conn = _get()
    if not cfg.ingest.allowed_roots:
        raise PermissionError(
            "ingest_folder_tool is disabled: no [ingest] allowed_roots are "
            "configured in the server's config.toml"
        )
    result = ingest_folder(
        Path(path), conn, cfg,
        recursive=recursive, glob=glob,
        category=category, tags=tags or [],
        lock=_lock,
        allowed_roots=tuple(Path(r) for r in cfg.ingest.allowed_roots),
    )
    return {
        "ingested": result.ingested,
        "updated": result.updated,
        "duplicates": result.duplicates,
        "errors": [{"path": p, "reason": r} for p, r in result.errors],
        "scanned": result.scanned,
    }


def _ingest_payload(r: IngestResult) -> dict[str, Any]:
    return {
        "doc_id": r.doc_id,
        "was_duplicate": r.was_duplicate,
        "was_updated": r.was_updated,
        "dedup_gate": r.dedup_gate,
        "title": r.title,
        "content_type": r.content_type,
        "n_chunks": r.n_chunks,
    }


@_tool(FETCHES_WEB_DESTRUCTIVE)
def ingest_url_tool(
    url: str,
    category: str | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch a URL and ingest its content (HTML, PDF, text, or markdown).

    If this URL was ingested before and its content has changed, the existing
    document is updated in place (same ID, tags kept) and "was_updated" is true.
    If category is omitted, URL-based heuristics from config.toml may supply one.

    Returns:
        {"doc_id", "was_duplicate", "was_updated", "dedup_gate", "title", "content_type", "n_chunks"}
    """
    cfg, conn = _get()
    r = ingest_url(url, conn, cfg, category=category, tags=tags or [], lock=_lock)
    return _ingest_payload(r)


_STORE_EXTENSIONS = (".htm", ".html", ".markdown", ".md", ".txt")


@_tool(DESTRUCTIVE)
def store_document_tool(
    content: str,
    filename: str,
    category: str | None = None,
    tags: list[str] | None = None,
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Store markdown, text or HTML content directly as a document.

    Without doc_id this never overwrites anything: it creates a new document
    (or returns the existing one if identical content is already stored, with
    "was_duplicate" true), even if the filename was used before.
    With doc_id it replaces that document's content, keeping its ID, tags
    and (unless category is given) category ("was_updated" true); an
    unknown doc_id is an error.

    Args:
        content: The full document text.
        filename: Name used for display and format detection; must end in
            .md, .markdown, .txt, .html or .htm.
        category: Optional category: set on a new document, or with doc_id
            replacing that document's category. A duplicate keeps its own.
        tags: Optional tags, merged into the document's existing tags.
        doc_id: ID of an existing document to replace; omit it (or pass
            "") to store new content.

    Returns:
        {"doc_id", "was_duplicate", "was_updated", "dedup_gate", "title", "content_type", "n_chunks"}
    """
    cfg, conn = _get()
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not name.lower().endswith(_STORE_EXTENSIONS):
        raise ValueError(
            f"filename must end in one of: {', '.join(_STORE_EXTENSIONS)} "
            f"(got {filename!r})"
        )
    data = content.encode("utf-8")
    if len(data) > cfg.web.max_upload_mb * 1024 * 1024:
        raise ValueError(f"content exceeds {cfg.web.max_upload_mb} MB cap")
    r = ingest_fetched(
        Fetched(data, "mcp", f"mcp:{name}"),
        conn, cfg,
        category=category, tags=tags or [],
        # Some MCP clients send "" for an omitted optional argument.
        filename_hint=name, lock=_lock, target_doc_id=doc_id or None,
    )
    return _ingest_payload(r)


@_tool(READ_ONLY)
def search_tool(
    query: str,
    category: str | None = None,
    tags: list[str] | None = None,
    limit: int = 10,
    mode: str = "hybrid",
) -> list[dict[str, Any]]:
    """Search the knowledge store.

    Args:
        query: Free-text query. Keyword matching also understands FTS5
            syntax ("exact phrase", prefix*, OR, NEAR(a b)); text that
            isn't valid syntax (half-life, C++) is matched as literal words.
        category: Restrict to a single category.
        tags: Restrict to documents carrying all given tags (AND).
        limit: Max hits to return.
        mode: "hybrid" (default), "fts" (keyword only), or "vec" (semantic only).

    Returns a list of hits, each with chunk_id, doc_id, score, fts_rank,
    vec_rank, vec_similarity, title_rank, matched_in, snippet, title,
    display_title, category, tags, source_uri, and content_type. With
    ``[search] titles`` on, a hit whose document's title has every query
    word carries ``title_rank`` and ``"title"`` in ``matched_in``.

    Confidence signal: RRF flattens ``score`` into a narrow band
    (~1/(60+rank)), so use ``fts_rank`` / ``vec_rank`` (1-indexed within
    each retriever's over-fetch window; None if not in that window) and
    ``matched_in`` (e.g. ``["fts", "vec"]``) to gauge how strong a hit is.
    A chunk in ``matched_in=["fts", "vec"]`` with both ranks near 1 is
    much stronger than one with only a single low rank. Ranks are relative
    to the other hits; ``vec_similarity`` isn't: it is the cosine similarity
    of query and chunk (None if the vector side didn't return the chunk).
    With the default BGE model, on-topic chunks tend to score around 0.75
    and unrelated text still around 0.6, so a best hit near 0.6 hints that
    nothing relevant was found. No cut-off has been measured.

    Title fields: ``title`` is the raw extractor metadata (may be null).
    ``display_title`` is always populated — prefer it for user-facing
    rendering; it falls back to the source URI's basename (filename or
    URL path segment) and then to ``"untitled <content_type>"``.
    """
    cfg, conn = _get()
    with _lock:
        hits = search(
            query, conn, cfg,
            category=category, tags=tags or [],
            limit=limit, mode=mode,  # type: ignore[arg-type]
        )
    return [search_hit_payload(h) for h in hits]


@_tool(READ_ONLY)
def get_document_tool(
    doc_id: str, include_text: bool = False
) -> dict[str, Any] | None:
    """Fetch a document's full metadata by id.

    Set include_text=True to also return the normalized extracted text. Returns
    None if the document is not found.
    """
    _, conn = _get()
    with _lock:
        doc = get_document(doc_id, conn, include_text=include_text)
    return asdict(doc) if doc else None


@_tool(READ_ONLY)
def list_documents_tool(
    category: str | None = None,
    tags: list[str] | None = None,
    since: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """List document metadata (no body text), most-recently-ingested first.

    Args:
        category: Filter to a single category.
        tags: AND-filter — docs must have all given tags.
        since: ISO8601 timestamp; only docs ingested at or after.
        limit / offset: Pagination.
    """
    _, conn = _get()
    with _lock:
        docs = list_documents(
            conn, category=category, tags=tags or [],
            since=since, limit=limit, offset=offset,
        )
    return [asdict(d) for d in docs]


@_tool(READ_ONLY)
def get_catalog_tool() -> dict[str, Any]:
    """Return facet counts and totals for the whole corpus.

    Returns:
        {"total_docs", "total_bytes", "categories": [{name, count}], "tags": [{name, count}]}
    """
    _, conn = _get()
    with _lock:
        summary = get_catalog(conn)
    return asdict(summary)


@_tool(DESTRUCTIVE)
def delete_document_tool(doc_id: str) -> dict[str, Any]:
    """Permanently delete a document, all its chunks, FTS/vec index rows, and blob.

    Returns {"deleted": True} on success or {"deleted": False, "reason": ...} if
    the document is unknown. Destructive: no undo.
    """
    cfg, conn = _get()
    with _lock:
        ok = _delete_document(doc_id, conn, cfg)
    if not ok:
        return {"deleted": False, "reason": "unknown doc_id"}
    return {"deleted": True}


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _resolve_public_base_url(cfg: Config) -> str | None:
    """Full URL prefix (no trailing slash) to prepend to /files/... links.

    Order:
    1. ``[network] public_base_url`` if set — the honest answer for
       Tailscale / LAN / reverse-proxy deploys.
    2. ``http://<host>:<port>`` only when host is loopback — fine for dev.
    3. None otherwise, since we can't guess a routable name for 0.0.0.0
       or a non-loopback bind. Caller should surface this to the user.
    """
    if cfg.network.public_base_url:
        return cfg.network.public_base_url.rstrip("/")
    if cfg.network.host in _LOOPBACK_HOSTS:
        return f"http://{cfg.network.host}:{cfg.network.port}"
    return None


@_tool(READ_ONLY)
def get_original_tool(
    doc_id: str, ttl_seconds: int = 3600
) -> dict[str, Any]:
    """Get a fetchable link (and local path) for a document's original file.

    Useful when the extracted text is ambiguous and the caller needs to
    consult the source directly. Blobs are content-addressed by sha256 and
    kept by default (``storage.keep_blobs = true``).

    Args:
        doc_id: The document id (as returned by ``search``/``list_documents``).
        ttl_seconds: How long the signed URL should stay valid. Clamped to
            [1, 86400]. Defaults to 3600 (1 hour).

    Returns:
        ``{"found": True, "filename", "content_type", "bytes", "url",
        "expires_at", "path", "url_unavailable_reason"}``
        or ``{"found": False, "reason": ...}`` if the document/blob is gone.

        ``url`` is null when ``[network] public_base_url`` isn't set and the
        server isn't on loopback — set that config knob to enable remote
        fetching. ``path`` is a local filesystem path, useful only for MCP
        clients on the same host as the server.
    """
    from alexandria.web.auth import get_or_create_session_secret
    from alexandria.web.signed_url import clamp_ttl, sign

    cfg, conn = _get()
    with _lock:
        info = lookup_blob_for(conn, doc_id)
    if info is None:
        return {"found": False, "reason": "unknown doc_id"}

    sha, ctype, src_uri = info
    if not cfg.storage.keep_blobs:
        return {"found": False, "reason": "original not retained (storage.keep_blobs = false)"}
    blob = blob_path(cfg, sha)
    if not blob.exists():
        return {"found": False, "reason": "original blob missing on disk"}

    filename = filename_from_source(src_uri, ctype, doc_id)
    size = blob.stat().st_size

    base = _resolve_public_base_url(cfg)
    url: str | None = None
    expires_at: str | None = None
    url_unavailable_reason: str | None = None

    if not cfg.web.enabled:
        url_unavailable_reason = (
            "web routes disabled ([web] enabled = false); use the local path"
        )
    elif base is None:
        url_unavailable_reason = (
            "no public URL: set [network] public_base_url to your reachable "
            "hostname (e.g. https://alexandria.example.com)"
        )
    else:
        secret = get_or_create_session_secret(cfg)
        exp, sig = sign(secret, doc_id, ttl_seconds=clamp_ttl(ttl_seconds))
        url = f"{base}/files/{doc_id}?exp={exp}&sig={sig}"
        expires_at = datetime.fromtimestamp(exp, tz=timezone.utc).isoformat(
            timespec="seconds"
        )

    return {
        "found": True,
        "filename": filename,
        "content_type": mime_for(ctype),
        "bytes": size,
        "url": url,
        "expires_at": expires_at,
        "path": str(blob),
        "url_unavailable_reason": url_unavailable_reason,
    }


@_tool(DESTRUCTIVE)
def rename_category_tool(old: str, new: str) -> dict[str, Any]:
    """Rename a category globally. If ``new`` already exists, documents merge under it.

    Returns {"affected": N} — the number of documents whose category changed.
    """
    _, conn = _get()
    with _lock:
        n = _rename_category(old, new, conn)
    return {"affected": n}


@_tool(DESTRUCTIVE)
def delete_category_tool(name: str) -> dict[str, Any]:
    """Unset the category on every document that carries it.

    Returns {"affected": N}.
    """
    _, conn = _get()
    with _lock:
        n = _delete_category(name, conn)
    return {"affected": n}


@_tool(DESTRUCTIVE)
def rename_tag_tool(old: str, new: str) -> dict[str, Any]:
    """Rename a tag globally. If any document already has ``new``, it's a no-op for that document (merge).

    Returns {"affected": N} — the number of documents where the rename applied.
    """
    _, conn = _get()
    with _lock:
        n = _rename_tag(old, new, conn)
    return {"affected": n}


@_tool(DESTRUCTIVE)
def delete_tag_tool(name: str) -> dict[str, Any]:
    """Remove a tag from every document that carries it.

    Returns {"affected": N}.
    """
    _, conn = _get()
    with _lock:
        n = _delete_tag(name, conn)
    return {"affected": n}


@_tool(DESTRUCTIVE)
def set_title_tool(doc_id: str, title: str) -> dict[str, Any]:
    """Set a document's title, e.g. when extraction found none or the wrong one.

    Whitespace is tidied. An empty title clears it, so the document shows its
    filename again. A later update to the document's content re-extracts it.

    Returns {"updated": True, "title", "display_title"}, or {"updated": False,
    "reason": ...} if the document is unknown.
    """
    _, conn = _get()
    with _lock:
        doc = (get_document(doc_id, conn)
               if _update_document_metadata(doc_id, conn, title=title) else None)
    if doc is None:
        return {"updated": False, "reason": "unknown doc_id"}
    return {"updated": True, "title": doc.title, "display_title": doc.display_title}


@_tool(DESTRUCTIVE)
def suggest_metadata_tool(
    doc_id: str, apply: bool = False
) -> dict[str, Any] | None:
    """Suggest a category + tags for a document via nearest-neighbor voting.

    No LLM — uses the chunk embeddings that already power search. For a
    given document, we average its chunk embeddings, find the K nearest
    documents in the corpus, and vote: categories/tags that appear on a
    large-enough fraction of neighbors become suggestions. Confidence is
    the agreement fraction.

    Inspectable by design: the ``neighbors`` field lists the source
    documents (with similarity) so you can see *why* a suggestion was
    made. Deterministic — same corpus + same doc always yields the same
    suggestion.

    Args:
        doc_id: The document id.
        apply: When True, write the suggested category + tags to the
            document via the same code path as ``update_document_metadata``
            (only fields with non-empty suggestions are written; the
            existing tag list is replaced with the suggestion, so review
            before applying). Default False.

    Returns None if the doc is unknown. Otherwise:
        {
          "doc_id",
          "current":   {"title", "category", "tags"},
          "suggested_category":   str | null,
          "suggested_tags":       [str, ...],
          "category_confidence":  0.0..1.0,
          "tag_confidences":      {tag: 0.0..1.0, ...},
          "neighbors": [
              {"doc_id", "display_title", "similarity", "category", "tags"},
              ...
          ],
          "applied": bool
        }

    Returns an empty suggestion (all fields null/empty, ``neighbors=[]``)
    when the corpus has no labeled neighbors yet — the classifier improves
    as you curate more of the store.
    """
    cfg, conn = _get()
    with _lock:
        s = suggest_metadata(doc_id, conn, cfg)
        if s is None:
            return None
        applied = False
        if apply and (s.suggested_category or s.suggested_tags):
            _update_document_metadata(
                doc_id, conn,
                category=s.suggested_category if s.suggested_category else ...,
                tags=s.suggested_tags if s.suggested_tags else None,
            )
            applied = True

    return suggestion_payload(s, applied)


@_tool(READ_ONLY)
def list_anchors_tool() -> list[dict[str, Any]]:
    """List every user-authored label anchor (categories + tags).

    Anchors are natural-language descriptions of what a label means; the
    classifier compares document embeddings against anchor embeddings
    for a zero-shot signal that doesn't depend on existing (possibly
    noisy) document labels.
    """
    _, conn = _get()
    with _lock:
        return [anchor_payload(a) for a in _anchors.list_anchors(conn)]


@_tool(DESTRUCTIVE)
def set_anchor_tool(kind: str, name: str, description: str) -> dict[str, Any]:
    """Create or update a label anchor.

    Args:
        kind: "category" or "tag".
        name: Label name (e.g. "bills", "physics").
        description: Short natural-language definition. A vague description
            ("physics stuff") matches everything weakly; a specific one
            ("condensed matter and quantum field theory papers, not
            general science news") matches sharply. Iterate.

    Re-embeds unconditionally on each write. Returns the stored anchor.
    """
    cfg, conn = _get()
    with _lock:
        a = _anchors.set_anchor(conn, cfg, kind, name, description)
    return anchor_payload(a)


@_tool(DESTRUCTIVE)
def delete_anchor_tool(kind: str, name: str) -> dict[str, Any]:
    """Delete a label anchor by (kind, name). Idempotent."""
    _, conn = _get()
    with _lock:
        ok = _anchors.delete_anchor(conn, kind, name)
    return {"deleted": ok}


@_tool(DESTRUCTIVE)
def import_anchors_tool(anchors: list[dict[str, Any]]) -> dict[str, Any]:
    """Bulk-upsert anchors from a list of {kind, name, description} objects.

    Existing anchors with the same (kind, name) are overwritten. Malformed
    items are collected into ``errors`` and don't abort the import.
    """
    cfg, conn = _get()
    with _lock:
        return _anchors.import_anchors(conn, cfg, anchors)


@_tool(READ_ONLY)
def export_anchors_tool() -> list[dict[str, Any]]:
    """Export every anchor as a portable JSON list — no embeddings, just
    source descriptions. Round-trips through ``import_anchors_tool``."""
    _, conn = _get()
    with _lock:
        return _anchors.export_anchors(conn)


@_tool(DESTRUCTIVE)
def suggest_metadata_bulk_tool(
    limit: int = 20,
    offset: int = 0,
    missing_only: bool = True,
    apply: bool = False,
) -> dict[str, Any]:
    """Batch-run suggest_metadata across candidate documents.

    Args:
        limit: Max docs to consider (paged with ``offset``).
        offset: Skip the first N candidates.
        missing_only: When True (default), only docs with no category AND
            no tags are considered. Set False to re-verify existing labels
            against embedding neighbors — useful when the corpus is known
            to be inaccurate and you want to spot disagreements.
        apply: When True, write every non-empty suggestion. Off by
            default; review first, apply once you trust the pool.

    Returns:
        {
          "scanned": N,
          "suggestions": [Suggestion, ...],   # docs with actionable output
          "applied":     [doc_id, ...],       # subset written when apply=True
        }

    Suggestion quality is only as good as the labels on nearby documents.
    If the existing taxonomy has errors, batch-applying will amplify them
    — use the doc-detail review flow (or the /suggest-metadata page) to
    curate a clean seed set first.
    """
    cfg, conn = _get()
    with _lock:
        r = suggest_metadata_bulk(
            conn, cfg,
            limit=limit, offset=offset,
            missing_only=missing_only, apply=apply,
        )
    return {
        "scanned": r.scanned,
        "suggestions": [suggestion_payload(s) for s in r.suggestions],
        "applied": list(r.applied),
    }


def run() -> None:
    """Entry point: run the MCP stdio server."""
    mcp.run()


# ---- Streamable HTTP transport (M7) -----------------------------------------


def validate_bind(host: str, auth_token: str | None, no_auth: bool) -> None:
    """Refuse to bind non-loopback interfaces without an auth strategy.

    Loud fail beats silently exposing the corpus. `--no-auth` is an explicit
    opt-out for trusted-network deployments (Tailscale/WireGuard/LAN).
    """
    if host in _LOOPBACK_HOSTS:
        return
    if no_auth:
        return
    if not auth_token:
        raise ValueError(
            f"refusing to bind non-loopback host {host!r} without an auth "
            "token; supply --auth-token-file / ALEXANDRIA_AUTH_TOKEN, or pass "
            "--no-auth to explicitly disable auth"
        )


def _extend_allowed_hosts(hosts: tuple[str, ...]) -> None:
    """Add extra Host: header values to FastMCP's DNS-rebinding allowlist.

    FastMCP defaults to loopback-only (`127.0.0.1:*`, `localhost:*`, `[::1]:*`).
    Any non-loopback deploy (Tailscale, LAN, reverse proxy) must add its own
    hostnames or the middleware returns 421 Misdirected Request before auth
    even runs.
    """
    if not hosts:
        return
    sec = mcp.settings.transport_security
    allowed = list(sec.allowed_hosts)
    origins = list(sec.allowed_origins)
    for h in hosts:
        for pat in (h, f"{h}:*"):
            if pat not in allowed:
                allowed.append(pat)
        for scheme in ("http", "https"):
            origin = f"{scheme}://{h}:*"
            if origin not in origins:
                origins.append(origin)
    sec.allowed_hosts = allowed
    sec.allowed_origins = origins


def build_http_app(
    auth_token: str | None,
    no_auth: bool,
    inner=None,
    allowed_hosts: tuple[str, ...] = (),
    *,
    cfg: Config | None = None,
    conn=None,
    lock: threading.Lock | None = None,
    read_keys: tuple | None = None,
):
    """Return the Streamable HTTP MCP app, wrapped with path-aware auth.

    `inner` lets tests inject a stub Starlette app; production callers omit it
    and get the real FastMCP streamable-http app. The FastMCP singleton's
    session manager can only be started once per process, so tests must not
    reuse the real one.

    When `cfg` is provided and `cfg.web.enabled`, browser-facing `/api/*`
    routes are mounted on the same ASGI app and gated by cookie-or-bearer
    auth. `/mcp` keeps bearer-only for MCP spec compliance.
    """
    from alexandria.web.middleware import SmartAuthMiddleware

    if inner is None:
        _extend_allowed_hosts(allowed_hosts)
        app = mcp.streamable_http_app()
    else:
        app = inner

    session_secret: bytes | None = None
    if cfg is not None and cfg.web.enabled and conn is not None and lock is not None:
        import atexit

        from alexandria.web.api import build_api_routes
        from alexandria.web.auth import get_or_create_session_secret
        from alexandria.web.jobs import JobQueue
        from alexandria.web.pages import build_page_routes

        job_queue = JobQueue(cfg, conn, lock)
        job_queue.start()
        atexit.register(job_queue.stop)

        session_secret = get_or_create_session_secret(cfg)
        for route in build_api_routes(cfg, conn, lock, jobs=job_queue):
            app.router.routes.append(route)
        for route in build_page_routes(
            cfg, session_secret, conn, lock, jobs=job_queue
        ):
            app.router.routes.append(route)

    if read_keys is None:
        read_keys = cfg.network.read_keys if cfg is not None else ()
    app.add_middleware(
        SmartAuthMiddleware,
        mcp_token=auth_token,
        session_secret=session_secret,
        no_auth=no_auth,
        read_keys=read_keys,
    )
    return app


def run_http(
    host: str,
    port: int,
    auth_token: str | None,
    no_auth: bool,
    allowed_hosts: tuple[str, ...] = (),
) -> None:
    """Entry point: run the MCP server over Streamable HTTP."""
    validate_bind(host, auth_token, no_auth)
    if not no_auth and not auth_token:
        raise ValueError(
            "no auth token available; set ALEXANDRIA_AUTH_TOKEN, pass "
            "--auth-token-file, configure [network] auth_token_file, or "
            "pass --no-auth"
        )
    import uvicorn

    cfg, conn = _get()
    uvicorn.run(
        build_http_app(
            auth_token, no_auth,
            allowed_hosts=allowed_hosts,
            cfg=cfg, conn=conn, lock=_lock,
        ),
        host=host,
        port=port,
    )


if __name__ == "__main__":
    run()
