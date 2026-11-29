"""What a read key may see, for the length of one tool call.

A read key is a bearer that Alexandria limits to some categories, never shows documents carrying
some tags, and lets call only the four read tools below. The middleware puts its ``Scope`` on the
request; the tool wrapper sets ``current_scope`` around the call, and every read path adds
``scope_sql`` to its query. With no scope (the full token, stdio, the CLI) nothing changes.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass

SCOPED_TOOLS = frozenset({"search_tool", "get_document_tool", "list_documents_tool", "get_catalog_tool"})


@dataclass(frozen=True)
class Scope:
    categories: frozenset[str]
    # Lowercased: tags are matched without regard to case.
    deny_tags: frozenset[str]


current_scope: ContextVar[Scope | None] = ContextVar("alexandria_scope", default=None)


def scope_sql(doc_alias: str) -> tuple[str, list[str]]:
    """A WHERE condition on documents aliased ``doc_alias`` for the current scope, and its params.

    ``("", [])`` with no scope. A document with no category is never in scope.
    """
    scope = current_scope.get()
    if scope is None:
        return "", []
    cats = sorted(scope.categories)
    sql = f"{doc_alias}.category IN ({','.join('?' * len(cats))})"
    params = list(cats)
    deny = sorted(scope.deny_tags)
    if deny:
        sql += (
            f" AND NOT EXISTS (SELECT 1 FROM tags st WHERE st.doc_id = {doc_alias}.id"
            f" AND lower(st.tag) IN ({','.join('?' * len(deny))}))"
        )
        params.extend(deny)
    return sql, params
