# Alexandria — Local Knowledge Store with MCP Interface

Status: **draft** · Owner: voidwolf · Last updated: 2026-07-10

## 1. Goals

- **Local-first, single-user.** One portable data directory, no external services required.
- **Ingest once, retrieve well.** Content-addressed deduplication; hybrid keyword + semantic search.
- **Mixed corpora.** Research papers and household bills coexist without one drowning out the other — categories and tags do the partitioning.
- **MCP-native.** Everything an MCP client (Claude Code, etc.) needs is exposed as tools.

Non-goals for v1: multi-user, remote sync, near-duplicate detection, LLM auto-classification, OCR of image-only PDFs.

## 2. Architecture

```
┌─────────────── MCP client (Claude Code, etc.) ───────────────┐
                              │
                        MCP stdio server
                              │
     ┌────────────────────────┼────────────────────────┐
     │                        │                        │
  Ingestion               Search API              Catalog API
     │                        │                        │
 Fetchers → Extractors → Normalizer → Hasher → Chunker → Embedder
                              │
                    ┌─────────┴─────────┐
                    │                   │
              SQLite (FTS5)     sqlite-vec (vectors)
              + metadata        (same DB file)
                    │
              blobs/  (original files, content-addressed by sha256)
```

The MCP server ships in two coexisting flavors: **stdio** for same-host clients (the original transport) and **Streamable HTTP** for remote agents on other machines (see §13). The tool surface (§8) is identical between the two.

**Data directory** — `$XDG_DATA_HOME/alexandria/`, falling back to `~/.local/share/alexandria/`. Overridable via `ALEXANDRIA_HOME` env var.

Contents:

- `alexandria.db` — SQLite with FTS5 + sqlite-vec extension. Metadata, full text, keyword index, and vector index all in one file.
- `blobs/<sha256[:2]>/<sha256>` — original file bytes, content-addressed. Kept for provenance and re-extraction.
- `config.toml` — user config (embedding model, chunk sizes, URL heuristics).

## 3. Ingestion pipeline

Each source (file or URL) flows through:

1. **Fetch** — get bytes + source metadata (path or URL, mtime, HTTP content-type).
2. **Content-type detect** — sniff magic bytes; classify as `pdf | html | txt | md`. Don't trust extensions blindly.
3. **Resolve against the corpus** (see §4). Known `file`/`url` source is *gate 1*; raw-bytes hash (`sha256_raw`) is *gate 2*. A hit skips re-processing and returns the existing `doc_id`; changed content from a known source becomes an in-place update.
4. **Extract** — text + structural metadata (title, author, publication date when available):
   - PDF: `pypdf` for text-first PDFs; fall back to `pdfplumber` if extracted text is empty. The title is the `/Title` metadata; when that's empty, as pdfTeX papers usually leave it, it's the first page's largest upright text (`pdfplumber`), so rotated margin stamps and drop caps are skipped.
   - HTML: `trafilatura` (main-content extraction, strips nav/ads/boilerplate).
   - TXT/MD: read as UTF-8; markdown is kept as-is (searchable as text). A markdown document's title is its first `# ` heading outside a code fence; plain text gets none.
5. **Normalize** — Unicode NFKC (folds superscript/subscript digits, Greek variants, compatibility math operators — the biggest win for LaTeX-generated PDFs), expand ligatures (ﬁ/ﬀ/ﬂ/ﬃ/ﬄ/st), strip zero-widths and soft hyphens, repair `word-\nword` line-break hyphenation, form-feed → paragraph, drop lone surrogates + C0/C1 control chars, collapse whitespace. See M11.
6. **Text hash** (`sha256_text`) → *dedup gate 3*. Catches re-exported PDFs, mirrored HTML, and format conversions of the same content.
7. **Chunk** — 800-token windows with 100-token overlap. Store chunk char offsets back into the full text.
8. **Embed** — per-chunk vectors. Default model recorded on the document so we can re-embed selectively when swapping models.
9. **Index** — INSERT (or, for an update, replace the document's rows in place) into `documents`, `chunks`, FTS5 mirrors, and `sqlite-vec` mirror in a single transaction.

Failure mode: on `ingest_folder`, a single bad file is skipped and reported in the `errors[]` return; the walk continues.

## 4. Deduplication and updates

Three gates, in this order, each cheap enough to always run:

| Gate | Key | Catches |
|---|---|---|
| 1. Source | `(source_kind, source_uri)`, `file`/`url` only | Same file/URL ingested again (unchanged → duplicate, changed → update) |
| 2. Raw bytes | `sha256(raw_bytes)` | Same file under different names/paths |
| 3. Normalized text | `sha256(normalized_text)` | Same content, different container (PDF↔HTML, re-export) |

A duplicate hit returns the existing `doc_id`, updates `last_seen_at`, appends the new source to `document_sources` (a document can have many sources) and merges any new tags.

### Resolution order

For every ingest the first matching rule wins.

1. **Explicit target** (`doc_id` / `--replaces` / "Upload new version"). Unknown target → `DocumentNotFound`. New source already belongs to a different doc → `SourceConflict`. Same bytes or same normalized text as the target → unchanged duplicate (`dedup_gate` `raw`/`text`). Same bytes or text as a *different* doc → `ContentConflict`. Otherwise the target is updated in place. A refused update changes nothing.
2. **No target, known `file`/`url` source.** Same bytes → duplicate (`dedup_gate="source"`). Same normalized text (e.g. a CRLF or whitespace-only change) → duplicate (`"text"`). Otherwise the source's document is updated in place (if this is its primary source, see *Sources on update*): same id, tags kept and merged, category untouched (the sweep always passes a category; it must not undo a manual recategorization). If the new content exactly matches a *different* document, the source is moved to that document and reported as a duplicate; the old document is kept even if it ends up with no sources.
3. **No target, unknown source — and always for `upload`/`mcp` sources.** Raw-bytes gate → duplicate; normalized-text gate → duplicate; else a new document. Uploads and Claude-authored notes carry only a filename, so they never match by source.

### What an update keeps and replaces

- **Keeps:** `id`, `category` (unless an explicit update passes one), existing tags.
- **Replaces:** hashes, content type, title/author/date, extracted text, extractor, embed model, byte size, chunks, `chunks_fts`, `chunks_vec`, `documents_fts` rows, and the stored original blob. `ingested_at` and `last_seen_at` are set to now. The classifier is not run.
- Only the replaced version is discarded; search never returns old text, and the old blob is unlinked after the transaction commits.
- Failures (extraction, embedding, or the DB transaction) leave the document exactly as it was.

### Sources on update

After an update the document has exactly one source: the one the new content came from (plus, for an identical edit to a note and its copy, the primary source — see below). Other sources are detached, since they still hold the old content and would otherwise make every sweep flip the document between files. A detached file is ingested as its own document on the next sweep.

A document found at several sources (a note and a copy of it) follows only its *primary* source: the oldest one that still exists (a file whose path is gone doesn't count). New content at any other source splits that source off into a document of its own (or onto an existing document it duplicates), detaching it in the same transaction, so an edited copy never takes over the original's id, category and tags. If the original file is gone, the copy is the primary source and updates the document in place. If the original file already holds the same new bytes (both got the same edit, e.g. mirrored folders), the copy also updates the document in place and the original stays attached as its primary source, so the result doesn't depend on which of the two is ingested first. The comparison is byte-for-byte: the same edit saved with different line endings in the two files still splits the copy off.

Near-duplicate detection (MinHash/simhash) is explicitly **out of scope for v1**.

## 5. Data model (SQLite)

```sql
documents (
  id            TEXT PRIMARY KEY,     -- ulid
  sha256_raw    TEXT NOT NULL UNIQUE,
  sha256_text   TEXT NOT NULL,        -- indexed, not unique
  content_type  TEXT NOT NULL,        -- pdf|html|txt|md
  title         TEXT,
  author        TEXT,
  published_at  TEXT,                 -- ISO8601 if known
  category      TEXT,                 -- single primary category
  extracted_text TEXT NOT NULL,       -- full normalized text
  extractor     TEXT NOT NULL,        -- e.g. 'pypdf@4.2'
  embed_model   TEXT NOT NULL,
  bytes         INTEGER NOT NULL,
  ingested_at   TEXT NOT NULL,
  last_seen_at  TEXT NOT NULL
);

document_sources (                    -- one doc, many sources
  doc_id       TEXT NOT NULL,
  source_kind  TEXT NOT NULL,         -- 'file' | 'url' | 'upload' | 'mcp'
  source_uri   TEXT NOT NULL,
  seen_at      TEXT NOT NULL,
  PRIMARY KEY (doc_id, source_kind, source_uri)
);

tags (
  doc_id  TEXT NOT NULL,
  tag     TEXT NOT NULL,
  PRIMARY KEY (doc_id, tag)
);

chunks (
  id          TEXT PRIMARY KEY,
  doc_id      TEXT NOT NULL,
  ord         INTEGER NOT NULL,
  start_char  INTEGER,
  end_char    INTEGER,
  text        TEXT NOT NULL
);

-- Virtual tables
documents_fts  -- FTS5 over title + extracted_text
chunks_fts     -- FTS5 over chunks.text
chunks_vec     -- sqlite-vec (chunk_id → embedding)
```

## 6. Search

Hybrid retrieval per query:

1. **FTS5** top-N (BM25) over `chunks_fts`, filtered by category/tags if provided.
2. **Vector** top-N over `chunks_vec` with the same filter.
3. **Fuse** with reciprocal rank fusion (RRF, `k=60`). No tuning parameters needed.
4. **Rerank (optional, later).** A cross-encoder if higher precision is wanted. Off by default.

Returned rows: `{chunk_id, doc_id, score, snippet, title, category, tags, source_uri}`.

## 7. Categorization

Two mechanisms, both explicit — no LLM auto-classification in v1:

1. **User-supplied at ingest.** `category` (single string) and `tags` (list). When provided, these always win.
2. **URL/domain heuristics** as defaults for `ingest_url` when the caller doesn't supply a category. Rules live in `config.toml`:

   ```toml
   [[category_rules]]
   host_glob = "arxiv.org"
   category  = "research"
   tags      = ["paper"]

   [[category_rules]]
   host_glob = "*.pge.com"
   category  = "bills"
   tags      = ["utility", "electric"]
   ```

   Path-glob rules for `ingest_folder` are a symmetric future addition; not in v1.

## 8. MCP tools (v1 surface)

```
ingest_folder(path, recursive=true, category?, tags?, glob?)
  → {ingested, updated, duplicates, errors: [{path, reason}, ...], scanned}

ingest_url(url, category?, tags?)
  → {doc_id, was_duplicate, was_updated, dedup_gate, title, content_type, n_chunks}

store_document(content, filename, category?, tags?, doc_id?)
  → {doc_id, was_duplicate, was_updated, dedup_gate, title, content_type, n_chunks}
    filename must be .md/.markdown/.txt/.html/.htm; size capped by the web
    max_upload_mb. Without doc_id it never overwrites an existing document;
    with doc_id it replaces that document's content.

search(query, category?, tags?, limit=10, mode="hybrid")
  → [{chunk_id, doc_id, score, snippet, title, category, tags, source_uri}, ...]

get_document(doc_id, include_text=false)
  → {full metadata + optional extracted_text}

list_documents(category?, tags?, since?, limit=50, offset=0)
  → paged list of doc metadata (no text body)

get_catalog()
  → {categories: [{name, count}], tags: [{name, count}], total_docs, total_bytes}
```

## 9. Configuration

`config.toml` in the data directory. Defaults shown; user only needs to override what they care about.

```toml
[embeddings]
model = "BAAI/bge-small-en-v1.5"   # 384-dim, higher MTEB than MiniLM
device = "cpu"                      # "cpu" | "cuda" | "mps"

[chunking]
tokens = 800
overlap = 100

[storage]
keep_blobs = true                   # keep original bytes for provenance

[http]
user_agent = "Alexandria/0.1 (+local knowledge store)"
respect_robots_txt = true
max_redirects = 5
timeout_seconds = 30

# [[category_rules]] entries as shown in §7
```

## 10. Repository layout

```
alexandria/
  pyproject.toml            # uv-managed, python 3.12+
  SPEC.md                   # this file
  src/alexandria/
    __init__.py
    server.py               # MCP stdio server (mcp SDK)
    config.py               # load config.toml
    db.py                   # sqlite connection, migrations, sqlite-vec load
    ingest/
      __init__.py           # orchestrator
      fetch.py              # file + http fetchers
      extract.py            # pdf/html/txt/md extractors
      hash.py               # raw + text hashers
      chunk.py
      embed.py              # sentence-transformers wrapper
    search.py               # FTS5 + vec + RRF
    catalog.py              # list/get/facets
    categorize.py           # URL heuristics
  tests/
    fixtures/               # small sample pdf/html/txt files
    test_ingest.py
    test_dedup.py
    test_search.py
    test_updates.py
    test_store.py
    test_cli.py
    test_mcp_store.py
```

## 11. Resolved defaults (previously "open questions")

| Question | Decision | Rationale |
|---|---|---|
| Data dir location | XDG (`$XDG_DATA_HOME/alexandria/`), fallback `~/.local/share/alexandria/`, override via `ALEXANDRIA_HOME` | Linux-idiomatic; still trivially portable |
| Embedding model | `BAAI/bge-small-en-v1.5` (384-dim) | Higher MTEB than MiniLM at similar cost; same vector dimensionality keeps `sqlite-vec` schema stable |
| URL fetch politeness | Respect robots.txt (config-toggleable); custom UA string; follow up to 5 redirects; 30s timeout | Safe default for a personal tool that may hit small sites |
| Blob retention | Keep originals by default; `storage.keep_blobs = false` opt-out | Disk is cheap; provenance and re-extraction are valuable |
| `ingest_folder` failure mode | Skip-and-continue, report per-file errors in `errors[]` | One bad PDF should never abort a nightly ingest |
| Chunk size / overlap | 800 tokens / 100 overlap | Reasonable default for BGE-small; tunable in config |

## 12. Milestones

1. **M1 — Skeleton.** Repo, config loader, SQLite schema + migrations, sqlite-vec loaded, no MCP yet. CLI to ingest a single file end-to-end.
2. **M2 — Ingest.** All four content types, all three dedup gates, folder walker, URL fetcher with heuristics.
3. **M3 — Search.** FTS5 + vec + RRF, filters by category/tags.
4. **M4 — MCP.** Wire the tools to the ingest/search/catalog layers. Manual test with Claude Code.
5. **M5 — Polish.** Fixture corpus + tests, README with install/config, error surfaces reviewed.
6. **M6 — Math-fidelity PDF backend.** Optional `marker` extractor (LaTeX-in-markdown output + surya OCR) selected via `[extractors.pdf] backend = "marker"`. Pypdf kept as fast default + robust fallback on marker failure. Server-primary deploy: install marker only where a GPU exists (`uv sync --extra marker`).
7. **M7 — Network transport.** Streamable HTTP MCP transport with bearer-token auth so agents on other machines can hit the corpus on the GPU server. See §13.
8. **M8 — Server deploy.** Live on a GPU host: `uv sync --extra marker`, `[network] host="0.0.0.0"` + `allowed_hosts` for mesh (Tailscale/WireGuard) reach, systemd `--user` unit. Not a code change; deploy-only.
9. **M9 — Adaptive PDF backend.** `[extractors.pdf] backend = "auto"` routes per-doc: pypdf if fast-path is enough, marker when math is present. Two cheap signals: LaTeX-family font names in the resource dict (CM/LM/TX/RTX/STIX/XITS/MathJax) and Greek+operator density in pypdf's output (default threshold 2.0 per 1000 chars). Empty pypdf text → marker for OCR.
10. **M10 — Marker thermal safety.** `marker_batch_size` caps surya's per-phase batch sizes (via `RECOGNITION_BATCH_SIZE` etc. env vars, set before marker import) so a small, thermal-constrained GPU stays under thermal budget. `marker_cooldown_seconds` sleeps between marker runs to help folder ingest recover between docs. Composes with an OS-level `nvidia-smi -pl` power cap applied via a systemd unit.
11. **M11 — Math-friendly text cleaner.** Upgrade `_normalize` from NFC → NFKC and add ligature folding, hyphenated line-break repair, soft-hyphen and lone-surrogate stripping, form-feed → paragraph, and C0/C1 control-char removal. Recovers most searchability for LaTeX-generated PDFs with zero model dependency. `backend="auto"` becomes advisory: it still runs the M9 math-density + font-name signals and logs them, but no longer routes to marker (SmolDocling on CPU benchmarked at 130–200s/page with hallucination risk at higher-quality prompts; marker on GPU remains available via explicit `backend="marker"` where the thermal budget allows it).

## 13. Network transport (M7)

Alexandria's MCP server ships in two flavors that coexist:

- **stdio** (`alexandria mcp`) — original transport, used when the client shares the host with the server.
- **Streamable HTTP** (`alexandria mcp-http`) — MCP's spec-preferred network transport (single `POST /mcp` returning JSON or an SSE stream). Enables remote agents on other machines to reach a central corpus (typically the GPU host that runs marker).

The legacy SSE-only transport is deprecated in the MCP spec; not implemented.

### 13.1 Auth

Static bearer token, verified at ASGI-middleware level before any tool dispatch. Client sends `Authorization: Bearer <token>`.

Token sources, highest priority first:

1. `ALEXANDRIA_AUTH_TOKEN` environment variable.
2. `--auth-token-file <path>` CLI flag.
3. `network.auth_token_file` in `config.toml` (default `$ALEXANDRIA_HOME/auth_token`, chmod-600).

Missing or wrong header → HTTP `401` before dispatch. Opt-out for trusted-network deployments (Tailscale, WireGuard, LAN-only): `--no-auth` flag, explicit only.

No token rotation without restart, no OAuth 2.1, no mTLS in v1.

**Read keys.** `[[network.read_keys]]` entries (`name`, `sha256` of the bearer, `categories`, optional `deny_tags`) add scoped, read-only bearers alongside the full token. A bearer whose SHA-256 matches one is accepted on `/mcp` only (`403 this key only reads through /mcp` elsewhere), and its scope rides on the request: the tool wrapper refuses any tool but `search_tool`, `get_document_tool`, `list_documents_tool` and `get_catalog_tool` (`this key can only read`), and sets a context variable around the call that every read path adds to its query. In scope means: the document's category is one of `categories` (a document with no category never is), and none of its tags is in `deny_tags`, compared lowercased. Search filters before ranking, `get_document_tool` answers `None` for an out-of-scope id as for an unknown one, and the catalog counts only in-scope documents. Startup fails on a hash that isn't 64 hex characters, an empty `categories` or a repeated name.

### 13.2 Bind and safety rail

Default bind: `127.0.0.1:8765`. `--host <ip>` to bind to other interfaces.

**Safety rail:** if the resolved host is not loopback (`127.0.0.1`, `localhost`, `::1`) AND neither an auth token nor `--no-auth` is present, the server refuses to start with a clear error. Loud fail beats silently exposing the corpus.

### 13.3 TLS

Out of scope for the app. Alexandria binds plain HTTP; TLS is expected to terminate at a reverse proxy (Caddy sample in README) or inside a mesh network (Tailscale/WireGuard). Cert management belongs in the proxy, not the app.

### 13.4 Concurrency

SQLite runs in WAL mode (multi-reader, single-writer). Writes retry `SQLITE_BUSY` at the connection layer with short exponential backoff (5 attempts, 10 ms → 160 ms). Concurrent search from many clients is fine; concurrent heavy ingest may see brief latency spikes but shouldn't error out.

### 13.5 Config

```toml
[network]
host = "127.0.0.1"
port = 8765
auth_token_file = "$ALEXANDRIA_HOME/auth_token"   # chmod 600

[[network.read_keys]]            # optional, any number (13.1)
name = "research-agent"
sha256 = "<sha256 of the bearer>"
categories = ["research"]
deny_tags = ["personal"]
```

Resolution order for each setting: CLI flag > env var > config file > default.

### 13.6 Client configuration

Remote MCP client (`~/.claude/mcp.json` on another machine):

```json
{
  "mcpServers": {
    "alexandria-remote": {
      "url": "https://alexandria.example.com/mcp",
      "headers": {
        "Authorization": "Bearer <token>"
      }
    }
  }
}
```

### 13.7 Deferred

Hot token rotation, per-token rate limiting, structured JSON logs, streaming tool responses for long ingests, mTLS / OAuth 2.1.
