from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from alexandria.scope import scope_sql
from alexandria.originals import basename_from_source


def display_title(
    title: str | None, source_uri: str | None, content_type: str
) -> str:
    """Human-readable title for UI + API responses.

    Precedence: real ``title`` (as extracted from the document) → basename
    of the source URI (filename or URL path segment) → ``"untitled <ctype>"``.
    Kept separate from the stored ``title`` field so callers that care about
    "did the extractor actually find a title" can still read the raw value.
    """
    if title:
        return title
    base = basename_from_source(source_uri)
    if base:
        return base
    return f"untitled {content_type}"


@dataclass
class DocumentRow:
    id: str
    content_type: str
    title: str | None                   # raw title from the extractor; may be null
    author: str | None
    published_at: str | None
    category: str | None
    bytes: int
    ingested_at: str
    last_seen_at: str
    tags: list[str]
    sources: list[dict]                 # [{source_kind, source_uri, seen_at}, ...]
    extracted_text: str | None = None
    display_title: str = ""             # never null; falls back to source basename


@dataclass
class CatalogSummary:
    total_docs: int
    total_bytes: int
    categories: list[dict]              # [{name, count}, ...]
    tags: list[dict]                    # [{name, count}, ...]


def _load_tags(conn: sqlite3.Connection, doc_id: str) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT tag FROM tags WHERE doc_id = ? ORDER BY tag", (doc_id,)
    )]


def _load_sources(conn: sqlite3.Connection, doc_id: str) -> list[dict]:
    return [
        {"source_kind": r[0], "source_uri": r[1], "seen_at": r[2]}
        for r in conn.execute(
            "SELECT source_kind, source_uri, seen_at FROM document_sources "
            "WHERE doc_id = ? ORDER BY seen_at",
            (doc_id,),
        )
    ]


def get_document(
    doc_id: str, conn: sqlite3.Connection, include_text: bool = False
) -> DocumentRow | None:
    cols = (
        "id, content_type, title, author, published_at, category, bytes, "
        "ingested_at, last_seen_at"
    )
    if include_text:
        cols += ", extracted_text"
    scope, scope_params = scope_sql("documents")
    where = f"id = ? AND {scope}" if scope else "id = ?"
    row = conn.execute(
        f"SELECT {cols} FROM documents WHERE {where}", (doc_id, *scope_params)
    ).fetchone()
    if row is None:
        return None

    sources = _load_sources(conn, doc_id)
    first_uri = sources[0]["source_uri"] if sources else None
    return DocumentRow(
        id=row[0],
        content_type=row[1],
        title=row[2],
        author=row[3],
        published_at=row[4],
        category=row[5],
        bytes=row[6],
        ingested_at=row[7],
        last_seen_at=row[8],
        extracted_text=row[9] if include_text else None,
        tags=_load_tags(conn, doc_id),
        sources=sources,
        display_title=display_title(row[2], first_uri, row[1]),
    )


def list_documents(
    conn: sqlite3.Connection,
    category: str | None = None,
    tags: list[str] | None = None,
    since: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[DocumentRow]:
    """List document metadata (no text body), filtered and paged."""
    params: list = []
    sql = (
        "SELECT d.id, d.content_type, d.title, d.author, d.published_at, "
        "d.category, d.bytes, d.ingested_at, d.last_seen_at FROM documents d"
    )

    if tags:
        placeholders = ",".join("?" * len(tags))
        sql += (
            f" JOIN (SELECT doc_id FROM tags WHERE tag IN ({placeholders}) "
            f"GROUP BY doc_id HAVING COUNT(DISTINCT tag) = ?) t ON t.doc_id = d.id"
        )
        params.extend(tags)
        params.append(len(tags))

    where: list[str] = []
    scope, scope_params = scope_sql("d")
    if scope:
        where.append(scope)
        params.extend(scope_params)
    if category:
        where.append("d.category = ?")
        params.append(category)
    if since:
        where.append("d.ingested_at >= ?")
        params.append(since)
    if where:
        sql += " WHERE " + " AND ".join(where)

    sql += " ORDER BY d.ingested_at DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    rows = conn.execute(sql, params).fetchall()
    result: list[DocumentRow] = []
    for r in rows:
        doc_id = r[0]
        sources = _load_sources(conn, doc_id)
        first_uri = sources[0]["source_uri"] if sources else None
        result.append(
            DocumentRow(
                id=doc_id,
                content_type=r[1],
                title=r[2],
                author=r[3],
                published_at=r[4],
                category=r[5],
                bytes=r[6],
                ingested_at=r[7],
                last_seen_at=r[8],
                tags=_load_tags(conn, doc_id),
                sources=sources,
                display_title=display_title(r[2], first_uri, r[1]),
            )
        )
    return result


def get_catalog(conn: sqlite3.Connection) -> CatalogSummary:
    scope, params = scope_sql("d")
    seen = f" WHERE {scope}" if scope else ""
    total_docs, total_bytes = conn.execute(
        f"SELECT COUNT(*), COALESCE(SUM(d.bytes), 0) FROM documents d{seen}", params
    ).fetchone()
    categories = [
        {"name": row[0], "count": row[1]}
        for row in conn.execute(
            f"SELECT d.category, COUNT(*) FROM documents d{seen or ' WHERE 1'} "
            "AND d.category IS NOT NULL GROUP BY d.category ORDER BY COUNT(*) DESC",
            params,
        )
    ]
    tag_rows = [
        {"name": row[0], "count": row[1]}
        for row in conn.execute(
            f"SELECT t.tag, COUNT(*) FROM tags t JOIN documents d ON d.id = t.doc_id{seen} "
            "GROUP BY t.tag ORDER BY COUNT(*) DESC",
            params,
        )
    ]
    return CatalogSummary(
        total_docs=total_docs,
        total_bytes=total_bytes,
        categories=categories,
        tags=tag_rows,
    )
