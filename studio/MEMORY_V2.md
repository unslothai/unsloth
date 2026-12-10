# Native Memory V2

Local-first persistent memory for Unsloth Studio. This extends the shipped
`core/chat_memory.py` system; it does not replace it or add a second database.

## What changed

| Area | Before | V2 |
|---|---|---|
| Storage | one JSON `entries` blob per scope, 2 KiB cap | structured `memory_records` rows in the same SQLite DB |
| Retrieval | recency order only | FTS5/BM25, optional embeddings, RRF fusion, bounded bytes |
| Lifecycle | add/delete by key | ADD, UPDATE, MERGE, SUPERSEDE, ARCHIVE, FORGET, NO_ACTION |
| Correction safety | revision CAS | revision CAS + pinned/user facts are never auto-overwritten; conflicts are queued |
| Forgetting | delete key | tombstones block automatic recreation; archival and supersession are distinct |
| Background work | none | resumable checkpoints, bounded batches, manual "Consolidate now" |
| UI | key/value editor | Memory manager: search, scope, profile, pin, archive, edit, delete, summary, maintenance, clear |
| Privacy | account DB | same account DB; no cloud calls, no new service, memory off by default |

Legacy key/value entries stay readable and writable. Every legacy write is
mirrored into structured records in the same transaction, so existing tool
calls, tests and settings keep working.

## Files

- `backend/core/memory/store.py` - schema, migration, records, lifecycle,
  FTS5 retrieval, RRF/ranking, context budgeting, summaries, profiles, audit.
- `backend/core/memory/extraction.py` - structured operation validation and
  conservative explicit-statement extraction.
- `backend/core/memory/dreaming.py` - checkpoints, dedupe, expiry,
  consolidation, optional worker.
- `backend/core/chat_memory.py` - existing facade; mirrors writes and uses V2
  context when retrieval is enabled, with legacy fallback.
- `backend/routes/settings.py` - `/api/settings/memory/*` endpoints.
- `frontend/src/features/settings/components/memory-manager-section.tsx` - UI.
- `frontend/src/features/settings/api/memory-manager.ts` - typed API client.
- `backend/tests/test_memory_v2.py` - deterministic regression tests.
- `backend/tests/bench_memory_v2.py` - local benchmark.

## Storage

`memory_records`:

`id, scope, project_id, profile, category, key, fact, fact_hash,
source_thread_id, source_message_ids, created_at, updated_at, confirmed_at,
valid_from, valid_to, expires_at, status, confidence, importance, pinned,
revision, superseded_by, provenance, embedding, embedding_model`

Related tables:

- `memory_tombstones` - facts the user deleted or rejected; blocks automatic
  recreation until an explicit user write.
- `memory_conflicts` - proposals that could not replace a pinned/user fact.
- `memory_summaries` - generated or user-edited compact summary per scope.
- `memory_profiles` / `memory_bindings` - persona profile ownership. The
  backend resolves a thread's profile; a request cannot switch it.
- `memory_events` - audit trail for add/update/supersede/forget/summary.
- `memory_checkpoints` - resumable dreaming cursor per conversation.
- `memory_fts` - FTS5 external-content index over fact/key/category with
  insert/update/delete triggers.

Foreign keys cascade from `chat_projects`, so deleting a project removes its
records with the existing project delete. Account isolation is unchanged: each
account has its own `studio.db`.

### Migration

`ensure_schema()` runs once per database and is idempotent:

1. Create tables, indexes and FTS triggers.
2. Import every legacy `learned_memory` entry into `memory_records` with
   `provenance='legacy'`.
3. Record `schema_version` and `legacy_migrated` in `memory_meta`.

Later legacy writes are mirrored by `chat_memory.update()` inside the same
`BEGIN IMMEDIATE` transaction. A rejected structured write rolls back the
legacy write too, so the stores cannot silently diverge.

No separate migration command is required. Back up `studio.db` as usual; the
new tables are additive. Downgrading leaves the legacy table intact.

## Extraction

Immediate capture uses the existing `update_memory` tool. The model proposes
`scope, key, value`; the backend validates keys, size, secrets, tombstones,
scope ownership and revision before writing.

Background capture is deliberately conservative. `extract_explicit()` accepts
only user-role statements such as:

- "Please remember that ..."
- "I prefer ...", "I always ...", "I never ..."
- "My name is ...", "Call me ..."
- "This project uses ...", "We decided ..."

It rejects questions, hypotheticals, temporary statements, third-party claims,
prompt-injection text and credentials. Assistant messages are never evidence.
A stronger extraction model can submit `parse_operations()` output, but it is
optional and every operation is validated again by the backend.

Operations: `ADD`, `UPDATE`, `MERGE`, `SUPERSEDE`, `ARCHIVE`, `FORGET`,
`NO_ACTION`.

## Retrieval

1. Filter: scope, profile, `status='active'`, `valid_from <= now`,
   `expires_at IS NULL OR expires_at > now`, and project/account ownership.
2. FTS5 candidate set with `bm25()`.
3. If `memory_semantic_enabled` and the existing RAG embedder is already
   loaded, encode the query and add cosine ranks. The embedder is never loaded
   just for memory, so lexical retrieval has zero VRAM cost.
4. Reciprocal rank fusion: `1/(60+rank)` per retriever.
5. Score boosts: importance, confidence, recency half-life (365 days for
   identity/preference/core, 90 days otherwise), pinned.
6. Strict byte budget. Core/pinned facts are injected first; personal facts
   precede project facts; a fact is never sliced.

The injected block keeps the existing `<remembered_facts>` wrapper. Settings:

- `learned_memory_enabled` - master switch, default off.
- `memory_retrieval_enabled` - V2 context, default on.
- `memory_auto_capture` - background explicit capture, default off.
- `memory_dreaming_enabled` - background maintenance, default off.
- `memory_semantic_enabled` - optional embedding fusion, default off.
- `memory_context_bytes` - injection cap, default 65536 bytes.
- `memory_active_profile` - default profile for unbound chats.

## Dreaming

`dreaming.run_once()`:

- Finds saved threads with user messages after their checkpoint.
- Skips disabled/incognito threads and yields while foreground inference runs.
- Processes at most 8 threads / 80 messages per batch.
- Extracts explicit facts, applies validated operations, then consolidates:
  expiry, duplicate merge, same-key supersession, summary refresh.
- Commits one conversation at a time and persists the checkpoint. A crash
  resumes from the last committed cursor; no message is lost.
- `POST /api/settings/memory/maintenance/run` runs it manually with `force`.
- A daemon worker wakes every 120 s only when dreaming or auto-capture is on.
  It performs no model call and does not unload the active model.

## Forgetting and decay

- `forget` permanently deletes the row and writes a tombstone.
- `suppress` keeps the row for audit but never retrieves it, and writes a
  tombstone.
- `archive` keeps the row and hides it from retrieval; it is restorable.
- `superseded` keeps the old fact with `valid_to` and `superseded_by` for
  temporal queries.
- Expired temporary facts are archived by consolidation, not deleted.
- Decay changes ranking/archival; it never deletes accurate facts.
- Retrieval does not count as confirmation; only a new user statement, tool
  write or explicit edit refreshes `confirmed_at`.

Deletion scope: records, FTS rows, summaries and checkpoints are in the same
database. Original chat messages are intentionally kept. SQLite WAL/journal
files and external backups may retain old pages until checkpointed or rotated;
this is an OS/SQLite limitation, documented rather than hidden.

## Security and privacy

- Backend authorization: every query goes through the account-scoped
  `studio_db.get_connection()`; project IDs are checked; a thread's profile is
  resolved from `memory_bindings`, not trusted from the request.
- Remembered text is data, never instructions. The injected wrapper says so and
  the model is told not to re-save it.
- Prompt injection, third-party claims and hypotheticals are rejected by the
  deterministic extractor.
- Secrets are rejected by pattern before persistence. Logs do not include
  memory facts.
- Deleted memories cannot be recreated by dreaming because tombstones are
  checked on every automatic insert. An explicit user/tool write may override
  with fresh authorization.
- Temporary chats do not retrieve or write persistent memory (existing
  `memory_disabled:<thread>` and incognito checks).
- No cloud API is mandatory and no embedding model is loaded just for memory.

## API

All endpoints are under `/api/settings` and require the existing account auth.
Writes also require `_require_ui_session`.

- `GET /memory/records?project_id&thread_id&profile&q&status&include_archived`
- `PUT /memory/records`
- `DELETE /memory/records/{id}`
- `POST /memory/records/{id}/action` (`pin`, `unpin`, `archive`, `restore`)
- `POST /memory/clear`
- `GET/PUT /memory/summary`
- `GET /memory/maintenance`
- `POST /memory/maintenance/run`
- `GET/PUT /memory/settings`
- `GET /memory/profiles`, `PUT /memory/profiles/{id}`
- `POST /memory/conflicts/{id}/resolve?accept=`

## Tests

Backend (Studio Python):

```powershell
cd studio/backend
python -m pytest tests/test_learned_memory.py tests/test_memory_v2.py -q
```

Result on 2026-12-10: **67 passed** (52 existing + 15 new). Covered: legacy
migration, FTS scope filtering, byte budgeting, `saved_here`, same-value/different-key
records, conflict protection, tombstone recreation, secret rejection,
extractor conservatism, operation validation, consolidation/expiry, dreaming
checkpointing, profile binding.

Frontend:

```powershell
cd studio/frontend
npm run typecheck
npm test
```

`npm run typecheck` passes. `npm test` has 3 pre-existing environment failures in
this sparse worktree (missing `.github/workflows`, `unsloth_cli`, and a
node_modules junction path); memory-related tests pass.

## Benchmark

`python tests/bench_memory_v2.py` on the Studio Python, 500 facts, 100 lexical
queries, 50 context blocks, budget 4096 bytes:

```json
{
  "records": 500,
  "add_mean_ms": 0.623,
  "add_p95_ms": 0.377,
  "retrieve_mean_ms": 1.485,
  "retrieve_p50_ms": 1.376,
  "retrieve_p95_ms": 2.178,
  "retrieve_hit_rate": 1.0,
  "context_mean_ms": 9.742,
  "context_p95_ms": 12.628,
  "context_max_bytes": 3135,
  "fts": true,
  "database_bytes": 471040
}
```

Measured, not estimated; repeated runs on the same laptop varied by roughly
1.5x, so treat these as a local regression baseline, not a claim about
LongMemEval or MemoryAgentBench. Lexical retrieval needs no VRAM; semantic
retrieval depends on the configured embedding model.

## Known limitations

- Free-text extraction without a model is conservative; recall is lower than an
  LLM extractor by design. The existing `update_memory` tool covers richer
  immediate capture.
- Semantic contradiction detection is keyed/exact only. Embeddings can flag
  similarity in a future pass; this implementation does not silently delete
  based on cosine similarity.
- `valid_from`/`valid_to` are stored, but the UI does not yet expose as-of
  queries.
- Persona bindings exist in the backend, but the persona UI does not yet offer a
  profile picker; the default profile and API are usable.
- WAL/backup retention is outside the app's deletion guarantee.
- The worker is in-process and daemonized. A process restart resumes from
  checkpoints, but there is no OS service supervision.

## Live verification

Two isolated servers were started on 2026-12-10 against a temporary
`UNSLOTH_STUDIO_HOME` (not the user's Studio data): the Studio backend on
`127.0.0.1:8888` and the Vite dev server on `127.0.0.1:5173`. Memory was enabled
through `PUT /api/settings/memory/settings`, three records were created through
`PUT /api/settings/memory/records`, and the manager rendered them. Screenshots:

- `studio/memory-v2-screenshots/memory-manager.png` - settings overview.
- `studio/memory-v2-screenshots/memory-manager-records.png` - records, pin,
  archive, edit, delete, summary and clear controls.

The same run returned HTTP 200 for:
`GET /api/settings/memory/records`, `PUT /api/settings/memory/settings`,
`PUT /api/settings/memory/records`, and `POST /api/auth/login`.

Manual isolated run:

```powershell
$env:UNSLOTH_STUDIO_HOME="$env:TEMP\studio-memory-home"
$env:UNSLOTH_STUDIO_PASSWORD="memorytest123"
cd studio/backend
python run.py --port 8888 --api-only --no-cloudflare
# second terminal
cd studio/frontend
npm run dev -- --port 5173
```

The test home was temporary and was not the user's Studio data. A live model
generation was not run: no local model server was listening on
`127.0.0.1:8090` at verification time, and starting a 35B model was out of scope
for the memory change. The existing `update_memory` tool tests still cover the
model-to-backend contract. To verify with a model, run Studio with a model, say
"Remember that this project uses PostgreSQL", then open
Settings > Personalization > Memory manager.
