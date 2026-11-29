from __future__ import annotations

import sqlite3
import struct
from dataclasses import dataclass
from typing import Literal, get_args

from alexandria.scope import scope_sql
from alexandria.catalog import display_title
from alexandria.config import Config
from alexandria.ingest.embed import embed_texts
from alexandria.rerank import rerank_scores

SearchMode = Literal["hybrid", "fts", "vec"]
SEARCH_MODES: tuple[str, ...] = get_args(SearchMode)

# How FTS combines a query's words. "and" (the default) runs the query as
# FTS5 syntax, falling back to quoted terms, so every word must match; "or"
# quotes every word and joins them with OR, so any word can (evals/REPORT.md).
FtsOperator = Literal["and", "or"]
FTS_OPERATORS: tuple[str, ...] = get_args(FtsOperator)

# RRF constant. Anserini's default; robust across corpora, no tuning knob.
RRF_K = 60

# Snippet highlight markers. Private-Use Area chars — safe because they can't
# appear in real text, so consumers can round-trip the snippet through their
# preferred format (markdown, HTML) without ever colliding with document
# content. Prior versions used '[' and ']' which mangled literal brackets.
SNIPPET_MARK_START = "\uE000"
SNIPPET_MARK_END = "\uE001"


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    doc_id: str
    score: float                    # RRF-fused; magnitude compressed by design
    snippet: str
    title: str | None               # raw extractor title; may be null
    category: str | None
    tags: list[str]
    source_uri: str | None
    content_type: str
    display_title: str = ""         # never null; prefer this for UI rendering
    # Rank signals. Because RRF flattens scores into a narrow band
    # (~1/(60+rank)), consumers that want a confidence signal should read
    # ranks instead. Position in each retriever's top-N list, 1-indexed;
    # None means the chunk didn't appear in that retriever's window.
    fts_rank: int | None = None
    vec_rank: int | None = None
    # Convenience view of which retrievers surfaced this chunk. In the
    # retrieval evals (evals/REPORT.md, H4) a top-ranked hit in both was
    # much more often relevant than one only the vector side found; no
    # FTS-only hit reached the top 10, so that comparison is untested.
    matched_in: tuple[str, ...] = ()
    # Cross-encoder score when the search reranked and this chunk was among
    # the ``rerank_top_n`` it scored; None otherwise. Higher is better.
    rerank_score: float | None = None
    # Cosine similarity of the query and chunk embeddings; None if the vector
    # side didn't return the chunk. Unlike the RRF score it isn't relative to
    # the other hits. BGE models put even unrelated text around 0.6, so it is
    # for comparing, not a probability; no "nothing relevant" cut-off has
    # been measured.
    vec_similarity: float | None = None
    # With title matching on, the document's rank among those whose title has
    # every query word, on the one chunk that got its credit; None otherwise.
    title_rank: int | None = None


def _serialize_vec(vec) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec.tolist())


def _eligible_rowids_subquery(
    category: str | None,
    tags: list[str] | None,
) -> tuple[str, list] | None:
    """SQL selecting the chunk rowids allowed by the filters, plus its params.

    None means "no filter". Returned as a subquery rather than a
    materialized list so large categories don't hit SQLite's bound-parameter
    limit (32766 in default builds). Both FTS5 and sqlite-vec accept it as
    ``rowid IN (...)``; sqlite-vec applies it before choosing the top k.
    """
    scope, scope_params = scope_sql("d")
    if not category and not tags and not scope:
        return None

    clauses: list[str] = [scope] if scope else []
    params: list = []
    sql = "SELECT c.rowid FROM chunks c JOIN documents d ON d.id = c.doc_id"

    if tags:
        # AND semantics: doc must carry every requested tag.
        placeholders = ",".join("?" * len(tags))
        sql += (
            f" JOIN (SELECT doc_id FROM tags WHERE tag IN ({placeholders}) "
            f"GROUP BY doc_id HAVING COUNT(DISTINCT tag) = ?) t ON t.doc_id = c.doc_id"
        )
        params.extend(tags)
        params.append(len(tags))

    if category:
        clauses.append("d.category = ?")
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    # The tag join's params come first, then the WHERE's in clause order.
    params.extend(scope_params)
    if category:
        params.append(category)

    return sql, params


def _quote_terms(query: str, joiner: str = " ") -> str | None:
    """Rewrite free text as an FTS5 expression of literal terms.

    Each whitespace-separated word becomes a quoted string, so punctuation
    is handed to the tokenizer instead of the query parser: ``half-life``
    becomes the phrase "half life" rather than a column filter. Words with
    no letters or digits are dropped. Returns None if nothing is left.
    The default joiner is FTS5's implicit AND; ``" OR "`` matches any word.
    """
    terms = [t for t in query.split() if any(ch.isalnum() for ch in t)]
    if not terms:
        return None
    return joiner.join('"' + t.replace('"', '""') + '"' for t in terms)


def _fts_search(
    conn: sqlite3.Connection,
    query: str,
    eligible: tuple[str, list] | None,
    limit: int,
    operator: FtsOperator = "and",
) -> list[tuple[int, str, str, str]]:
    """Return [(rowid, chunk_id, doc_id, snippet)] ordered by BM25 rank.

    The query is first tried as FTS5 syntax, so callers can still use
    phrases, ``prefix*``, ``OR`` and ``NEAR()``. Ordinary text often isn't
    valid syntax (``what's``, ``half-life``, ``C++``), so on a syntax error
    it is retried as quoted literal terms instead of yielding nothing.
    With ``operator="or"`` only the quoted terms, OR-joined, are run.
    """
    sql = (
        "SELECT rowid, chunk_id, doc_id, "
        f"snippet(chunks_fts, 2, '{SNIPPET_MARK_START}', '{SNIPPET_MARK_END}', '…', 12) "
        "FROM chunks_fts WHERE chunks_fts MATCH ?"
    )
    params: list = []
    if eligible is not None:
        sub_sql, sub_params = eligible
        sql += f" AND rowid IN ({sub_sql})"
        params.extend(sub_params)
    sql += " ORDER BY rank LIMIT ?"
    params.append(limit)

    if operator == "and":
        try:
            return conn.execute(sql, [query, *params]).fetchall()
        except sqlite3.OperationalError:
            pass
    quoted = _quote_terms(query, " OR " if operator == "or" else " ")
    if quoted is None:
        return []
    try:
        return conn.execute(sql, [quoted, *params]).fetchall()
    except sqlite3.OperationalError:
        return []


def _title_search(
    conn: sqlite3.Connection,
    query: str,
    eligible: tuple[str, list] | None,
    limit: int,
) -> list[str]:
    """Doc ids whose title has every query word, best BM25 over titles first.

    Same AND rule as the keyword side: the query as FTS5 syntax, then as
    quoted words. The column filter limits matching, and so BM25, to the
    title, so a long body can't move a document up this list.
    """
    sql = "SELECT doc_id FROM documents_fts WHERE documents_fts MATCH ?"
    params: list = []
    if eligible is not None:
        sub_sql, sub_params = eligible
        sql += f" AND doc_id IN (SELECT doc_id FROM chunks WHERE rowid IN ({sub_sql}))"
        params.extend(sub_params)
    sql += " ORDER BY rank LIMIT ?"
    params.append(limit)

    for expr in (query, _quote_terms(query)):
        if expr is None:
            break
        try:
            return [r[0] for r in conn.execute(sql, [f"title : ({expr})", *params])]
        except sqlite3.OperationalError:
            continue
    return []


def _vec_search(
    conn: sqlite3.Connection,
    query_vec_bytes: bytes,
    eligible: tuple[str, list] | None,
    limit: int,
) -> list[tuple[int, float]]:
    """Return [(rowid, distance)] from sqlite-vec KNN."""
    sql = (
        "SELECT chunk_rowid, distance FROM chunks_vec "
        "WHERE embedding MATCH ? AND k = ?"
    )
    params: list = [query_vec_bytes, limit]

    if eligible is not None:
        sub_sql, sub_params = eligible
        sql += f" AND chunk_rowid IN ({sub_sql})"
        params.extend(sub_params)

    return conn.execute(sql, params).fetchall()


def _load_hit(conn: sqlite3.Connection, rowid: int) -> tuple[str, str, str, str, str | None, str | None, str]:
    """Return (chunk_id, doc_id, chunk_text, title, category, source_uri, content_type)."""
    row = conn.execute(
        """
        SELECT
            c.id,
            c.doc_id,
            c.text,
            d.title,
            d.category,
            (SELECT source_uri FROM document_sources s
              WHERE s.doc_id = d.id ORDER BY s.seen_at LIMIT 1),
            d.content_type
        FROM chunks c
        JOIN documents d ON d.id = c.doc_id
        WHERE c.rowid = ?
        """,
        (rowid,),
    ).fetchone()
    return row


def _load_tags(conn: sqlite3.Connection, doc_id: str) -> list[str]:
    return [
        r[0] for r in conn.execute(
            "SELECT tag FROM tags WHERE doc_id = ? ORDER BY tag", (doc_id,)
        )
    ]


def format_snippet_markdown(s: str) -> str:
    """Turn PUA highlight sentinels into Markdown bold markers."""
    return s.replace(SNIPPET_MARK_START, "**").replace(SNIPPET_MARK_END, "**")


def format_snippet_plain(s: str) -> str:
    """Strip PUA highlight sentinels entirely."""
    return s.replace(SNIPPET_MARK_START, "").replace(SNIPPET_MARK_END, "")


def _rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal rank fusion. Input: list of ranked rowid lists. Output: rowid → fused score."""
    scores: dict[int, float] = {}
    for ranked in rankings:
        for rank, rowid in enumerate(ranked, start=1):
            scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (k + rank)
    return scores


def search(
    query: str,
    conn: sqlite3.Connection,
    cfg: Config,
    category: str | None = None,
    tags: list[str] | None = None,
    limit: int = 10,
    mode: SearchMode = "hybrid",
    rrf_k: int = RRF_K,
    fts_operator: FtsOperator = "and",
    rerank: bool = False,
    titles: bool | None = None,
) -> list[SearchHit]:
    """Hybrid keyword + semantic retrieval, RRF-fused, category/tag filtered.

    ``rrf_k`` and ``fts_operator`` exist for the retrieval evals; their
    defaults are the shipped behaviour. ``rerank`` re-orders the top
    ``cfg.search.rerank_top_n`` fused chunks by a cross-encoder's score,
    keeps the rest in fused order behind them, then applies ``limit``.
    ``titles`` (default ``cfg.search.titles``) fuses in a third list where
    keyword search runs: documents whose title has every query word, each
    credited to its best candidate chunk, or its first chunk if it has none.
    """
    if titles is None:
        titles = cfg.search.titles
    if fts_operator not in FTS_OPERATORS:
        raise ValueError(f"fts_operator must be one of {FTS_OPERATORS}, got {fts_operator!r}")
    if not query.strip():
        return []

    eligible = _eligible_rowids_subquery(category, tags)
    # Reranking needs top-N candidates, so it can widen the fetch.
    over_fetch = max(limit * 3, 30, cfg.search.rerank_top_n if rerank else 0)

    fts_rows = (
        _fts_search(conn, query, eligible, over_fetch, fts_operator)
        if mode in ("hybrid", "fts") else []
    )
    fts_by_rowid: dict[int, str] = {r[0]: r[3] for r in fts_rows}  # rowid → snippet
    fts_ranked = [r[0] for r in fts_rows]

    vec_ranked: list[int] = []
    vec_similarity_by_rowid: dict[int, float] = {}
    if mode in ("hybrid", "vec"):
        q_vec = embed_texts(
            [cfg.embeddings.query_instruction + query], cfg.embeddings
        )[0]
        vec_rows = _vec_search(conn, _serialize_vec(q_vec), eligible, over_fetch)
        vec_ranked = [r[0] for r in vec_rows]
        # sqlite-vec gives L2 distance; embeddings are unit vectors, so the
        # cosine similarity is 1 - d²/2.
        vec_similarity_by_rowid = {rowid: 1.0 - d * d / 2 for rowid, d in vec_rows}

    if mode == "fts":
        fused = {rowid: 1.0 / (rrf_k + i + 1) for i, rowid in enumerate(fts_ranked)}
    elif mode == "vec":
        fused = {rowid: 1.0 / (rrf_k + i + 1) for i, rowid in enumerate(vec_ranked)}
    else:
        fused = _rrf([fts_ranked, vec_ranked], rrf_k)

    # A document's title is one entry for all its chunks, so its rank goes to
    # the chunk fusion already ranks highest, or its first if none made it.
    title_rank_by_rowid: dict[int, int] = {}
    if titles and mode in ("hybrid", "fts"):
        for rank, doc_id in enumerate(_title_search(conn, query, eligible, over_fetch), 1):
            chunks = [r[0] for r in conn.execute(
                "SELECT rowid FROM chunks WHERE doc_id = ? ORDER BY ord", (doc_id,))]
            if not chunks:
                continue
            candidates = [c for c in chunks if c in fused]
            rowid = max(candidates, key=fused.__getitem__) if candidates else chunks[0]
            fused[rowid] = fused.get(rowid, 0.0) + 1.0 / (rrf_k + rank)
            title_rank_by_rowid[rowid] = rank

    # Per-retriever rank lookup, 1-indexed. Populated for every fetched
    # rowid regardless of mode; missing means "not in this retriever's window".
    fts_rank_by_rowid = {rowid: i + 1 for i, rowid in enumerate(fts_ranked)}
    vec_rank_by_rowid = {rowid: i + 1 for i, rowid in enumerate(vec_ranked)}

    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)

    rows: dict[int, tuple] = {}
    rerank_by_rowid: dict[int, float] = {}
    if rerank and ordered:
        head = ordered[:cfg.search.rerank_top_n]
        for rowid, _ in head:
            if (row := _load_hit(conn, rowid)) is not None:
                rows[rowid] = row
        head = [kv for kv in head if kv[0] in rows]
        scores = rerank_scores(
            query, [rows[rowid][2] for rowid, _ in head],
            cfg.search.rerank_model, cfg.embeddings.device,
        ) if head else []
        rerank_by_rowid = {rowid: s for (rowid, _), s in zip(head, scores)}
        # A stable sort, so equal scores keep their fused order.
        head.sort(key=lambda kv: rerank_by_rowid[kv[0]], reverse=True)
        ordered = head + ordered[cfg.search.rerank_top_n:]

    hits: list[SearchHit] = []
    for rowid, score in ordered[:limit]:
        row = rows.get(rowid) or _load_hit(conn, rowid)
        if row is None:
            continue
        chunk_id, doc_id, chunk_text, title, doc_category, source_uri, content_type = row
        snippet = fts_by_rowid.get(rowid)
        if not snippet:
            snippet = chunk_text[:200] + ("…" if len(chunk_text) > 200 else "")
        fts_rank = fts_rank_by_rowid.get(rowid)
        vec_rank = vec_rank_by_rowid.get(rowid)
        matched: list[str] = []
        if fts_rank is not None:
            matched.append("fts")
        if vec_rank is not None:
            matched.append("vec")
        title_rank = title_rank_by_rowid.get(rowid)
        if title_rank is not None:
            matched.append("title")
        hits.append(
            SearchHit(
                chunk_id=chunk_id,
                doc_id=doc_id,
                score=score,
                snippet=snippet,
                title=title,
                category=doc_category,
                tags=_load_tags(conn, doc_id),
                source_uri=source_uri,
                content_type=content_type,
                display_title=display_title(title, source_uri, content_type),
                fts_rank=fts_rank,
                vec_rank=vec_rank,
                matched_in=tuple(matched),
                rerank_score=rerank_by_rowid.get(rowid),
                vec_similarity=vec_similarity_by_rowid.get(rowid),
                title_rank=title_rank,
            )
        )
    return hits
