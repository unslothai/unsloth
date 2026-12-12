# Native Memory V2

Local-first persistent memory for Unsloth Studio. It extends the shipped
`core/chat_memory.py` system instead of replacing it: records live in the same
account SQLite database, and the legacy `learned_memory` table remains the
compatibility layer.

## What changed

| Area | Before | V2 |
|---|---|---|
| Storage | one JSON `entries` blob per scope, 2 KiB cap | structured `memory_records` rows in the same SQLite DB |
| Retrieval | recency order only | FTS5/BM25, optional local embeddings, RRF fusion, byte-bounded packing |
| Lifecycle | add/delete by key | ADD, UPDATE, MERGE, SUPERSEDE, ARCHIVE, FORGET, NO_ACTION |
| Correction safety | revision CAS | revision CAS + pinned/user facts are never auto-overwritten; conflicts are queued for review |
| Forgetting | delete key | scoped source epochs prevent replay of old messages alongside hash-only tombstones |
| Background work | none | resumable checkpoints, bounded batches, per-account workers, manual "Consolidate now" |
| UI | key/value editor | Memory manager: search, scope, profile, pin, archive, restore, edit, delete, summary, maintenance, clear |
| Privacy | account DB | same account DB, no remote embedding calls, memory off by default |

Selected facts are sent with the chat prompt to the active inference provider.
Facts are quoted and delimited as untrusted context. Prompt wording alone
cannot guarantee that a model ignores instructions in a stored fact.

Default-profile legacy entries stay readable and writable. Legacy writes and
their structured counterparts share a transaction. Other profiles give the
same tools and API a view of their own structured records.

## Files

- `backend/core/memory/store.py` - schema v3, migration, records, lifecycle,
  FTS5 retrieval, ranking, context budgeting, profiles, tombstones, audit.
- `backend/core/memory/extraction.py` - structured operation validation and
  conservative explicit-statement extraction.
- `backend/core/memory/dreaming.py` - checkpoints, dedupe, expiry,
  consolidation, per-account workers.
- `backend/core/chat_memory.py` - existing facade; mirrors writes, uses V2
  context when retrieval is enabled. Legacy fallback is limited to the default
  profile. Other profiles use their own recent facts when ranking is disabled.
- `backend/routes/settings.py` - `/api/settings/memory/*` endpoints.
- `backend/routes/inference.py` - `_connection_memory_window`, the context
  budget fix mirrored from upstream PR #22712.
- `frontend/src/features/settings/components/memory-manager-section.tsx` - UI.
- `frontend/src/features/settings/api/memory-manager.ts` - typed API client.
- `backend/tests/test_memory_v2.py` - deterministic regression tests.
- `backend/tests/bench_memory_v2.py` - scale benchmark.

## Storage

`memory_records`:

`id, scope, project_id, profile, category, key, fact, fact_hash,
source_thread_id, source_message_ids, created_at, updated_at, confirmed_at,
valid_from, valid_to, expires_at, status, confidence, importance, pinned,
revision, superseded_by, provenance, embedding, embedding_model`

Related tables:

- `memory_tombstones` - hashes of deleted or rejected facts. Monotonic IDs
  give each profile and personal or project scope a deletion cutoff.
- `memory_source_epochs` - user message IDs and the latest tombstone ID
  at insertion. No message body, fact text or model output.
- `memory_conflicts` - reviewable proposals that could not replace a pinned or
  user-edited fact. Deduplicated per profile/key/pending state.
- `memory_summaries` - generated or user-edited compact summary per scope.
- `memory_profiles` / `memory_bindings` - organizational profile namespaces. A
  thread binding can be read-only (`can_write=0`).
- `memory_events` - bounded audit trail for add/update/supersede/forget/summary.
- `memory_checkpoints` - resumable dreaming cursor per conversation.
- `memory_fts` - FTS5 external-content index over fact/key/category with
  insert/update/delete triggers.
- `memory_meta` - `schema_version` and migration flags.

`SCHEMA_VERSION = 3`. `ensure_schema()` upgrades v0/v1/v2 databases in place. A
database stamped with a newer schema version is left untouched rather than
partially rewritten, so a downgraded Studio cannot corrupt a newer one.

Foreign keys cascade from `chat_projects`; project deletion also clears
conflicts, tombstones and summaries for that project. Account isolation is
unchanged: each account has its own `studio.db`.

### Migration

`ensure_schema()` runs once per database and is idempotent:

1. Create tables, indexes and FTS triggers.
2. Import every legacy `learned_memory` entry into `memory_records` with
   `provenance='legacy'`.
3. Record `schema_version` and `legacy_migrated` in `memory_meta`.

Later legacy writes are mirrored by `chat_memory.update()` inside the same
`BEGIN IMMEDIATE` transaction. A rejected structured write rolls back the
legacy write too, so the stores cannot silently diverge.

Version 3 adds one small table, two chat message triggers and a scope index.
No separate command, chat rewrite or history backfill is required. Existing
tombstones apply immediately. A missing source stamp counts as zero. Older
schema-aware builds refuse v3. Legacy-only builds can see the legacy table
but lack replay protection and cannot see structured-only records.

## Identity model

- **Account** is the authentication and security boundary. Every connection
  comes from the account-scoped `studio_db`, so one account cannot read another
  account's database.
- **Profile** is an organizational namespace inside an account (for example a
  persona or assistant character), not a second authenticated principal.
  Ownership is enforced server-side: id-based routes resolve the record and
  return 404 when it belongs to another profile, list/conflict/clear operations
  are filtered to the active profile, and a thread binding with
  `can_write=0` rejects writes with 403.
- **Scope** is `personal`, `project` or `general`-style routing inside a
  profile. `scope=all` clears exactly one profile, never every profile.

## Extraction

Immediate capture uses the existing `update_memory` tool. The model proposes
`scope, key, value`; the backend validates keys, size, secrets, tombstones,
scope ownership and revision before writing. Auto-extracted keys get a
deterministic hash suffix so two different extracted facts cannot silently
supersede each other through a generic key.

An immediate change requires an executable Memory tool and a successful tool
result. The Tools switch controls the general Studio tool catalog. Eligible
memory-enabled chats can also get a memory-only tool loop. Automatic capture
processes persisted user messages separately, even when the Memory tool is
unavailable. It can run after the model replies. The model is instructed to
confirm persistent changes only after a successful Memory tool result.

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
   `expires_at IS NULL OR expires_at > now`, project/account ownership.
2. FTS5 candidate set with `bm25()`; stopword-only and non-memory-intent
   queries return nothing instead of arbitrary recent facts.
3. If `memory_semantic_enabled` and the existing RAG embedder is already
   loaded, encode the query and add cosine ranks. The embedder is never loaded
   just for memory, and remote embedders are not used, so lexical retrieval has
   zero VRAM cost and semantic fusion needs no network call.
4. Reciprocal rank fusion: `1/(60+rank)` per retriever, deterministic tie-break
   by record id.
5. Score boosts: importance, confidence, recency half-life (365 days for
   identity/preference/core, 90 days otherwise), pinned.
6. Pinned facts are injected first, then core and personal facts before project
   facts. Strict byte budget; a fact is never sliced.

The injected block keeps the existing `<remembered_facts>` wrapper and escapes
any wrapper text found inside stored facts. Settings:

- `learned_memory_enabled` - master switch, default off.
- `memory_retrieval_enabled` - V2 context, default on.
- `memory_auto_capture` - background explicit capture, default off.
- `memory_dreaming_enabled` - background maintenance, default off.
- `memory_semantic_enabled` - optional embedding fusion, default off.
- `memory_context_bytes` - injection cap, default 65536 bytes; the benchmark
  exercises a 4096-byte cap.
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
- Runs under a `_run_lock`, and workers are created per account with
  `account_context.account_thread`, so one account's maintenance cannot touch
  another account's database.
- `POST /api/settings/memory/maintenance/run` runs it manually with `force`.
- A daemon worker wakes every 120 s only when dreaming or auto-capture is on.
  It performs no model call and does not unload the active model.

## Forgetting and decay

- `forget` permanently deletes the row, writes a hash-only tombstone, purges
  related conflicts/proposals/summaries, and removes the fact from the legacy
  mirror when it belongs to the default profile.
- `suppress` keeps the row for audit but never retrieves it, and writes a
  tombstone. A suppressed proposal cannot be restored.
- `archive` keeps the row and hides it from retrieval; it is restorable.
- `superseded` keeps the old fact with `valid_to` and `superseded_by` for
  temporal queries.
- Expired temporary facts are archived by consolidation, not deleted.
- Decay changes ranking/archival; it never deletes accurate facts.
- Retrieval does not count as confirmation; only a new user statement, tool
  write or explicit edit refreshes `confirmed_at`.
- User edits and pins win. A conflicting automatic write is stored as a
  pending conflict for review instead of replacing the fact; the `update_memory`
  tool reports the conflict and keeps it reviewable.

Deletion scope: records, FTS rows, summaries and checkpoints live in the same
database. Original chat messages are intentionally kept. SQLite WAL/journal
files, FTS shadow pages, backups and filesystem snapshots may retain old bytes
until checkpointed, vacuumed or rotated; this is an OS/SQLite limitation. V2
provides logical forgetting, not a verified forensic erase of every copy.

### Replay after deletion

In a two-chat regression the tool stored “fictional dog is named Lumen”.
After correction and deletion, consolidation first processed the original
user turn and extracted “fictional dog's name is Lumen” under another key.
Both the text hash and key changed. A checkpoint records progress and cannot
prove authorization to write.

SQLite now records the latest account-local tombstone ID when inserting a
user message. Automatic inserts, confirmations, extracted updates and merges
check every source against the latest tombstone in the destination profile
and scope inside the write transaction. A stale, missing or unverifiable
source after a deletion cannot create a record or update its legacy mirror.
The same rule applies to delayed tools, retries and unprocessed messages
after restart. Changing the text, key or checkpoint cannot refresh a stamp.
Upserts keep the original stamp. Pruning retains an ID with epoch zero to
prevent reinsertion from refreshing it. Forked ancestry and marked external
imports receive zero. No source timestamps or model judgments decide ordering.

This deliberately skips **pending** evidence in the affected scope, including
unrelated clauses whose independence cannot be established. Already stored
independent facts survive. Other profiles and projects keep their own cutoffs.
After a cutoff, a proposed fact must also match a deterministic declaration
in a current user turn. A new question in an old chat cannot authorize a
model to copy its answer into memory. Richer phrasing may need manual entry.
For a single explicit request the tool can save the parsed declaration
instead of a paraphrase. An exact tombstone requires a matching new
“Remember that …” command, supported explicit correction or human edit.
Relearning leaves the old barrier in place.

This protects attributed historical evidence. It cannot recognize every
semantic alias, identify an unmarked copy submitted as a new declaration,
or retroactively clean up unrelated-looking records already stored before
deletion. Review and delete orphan aliases individually in Memory Manager.
User-edited summaries and original chats are separate from active memory.

## Security and privacy

- Backend authorization: every query goes through the account-scoped
  `studio_db.get_connection()`; project IDs are checked; id-based memory routes
  verify record ownership against the active profile and scope.
- Read-only enforcement is server-side in `_memory_can_write`, not only in the
  UI. A thread binding with `can_write=0` cannot be bypassed by calling the API
  or by a model-generated tool operation.
- A thread's profile is resolved from `memory_bindings`, not trusted from the
  request; a request cannot silently switch another profile's data.
- Remembered text is data, never instructions. The injected wrapper says so and
  the model is told not to re-save it.
- The deterministic extractor rejects the prompt-injection, third-party and
  hypothetical phrasings it recognizes.
- Secrets are rejected by pattern before persistence, including summary text.
  Logs do not include memory facts.
- Forget and clear also remove matching default-profile legacy entries.
  Generated summaries derive from active records.
- Temporary chats do not retrieve or write persistent memory (existing
  `memory_disabled:<thread>` and incognito checks).
- No cloud API is mandatory and no embedding model is loaded just for memory.

## API

All endpoints are under `/api/settings` and require the existing account auth.
Writes also require `_require_ui_session`; GET endpoints are UI-session gated.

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

## Memory manager

The settings tab offers profile selection and creation (name field plus
Create), scope selection, search, status filters, add/edit/delete, pin, archive,
restore, source-chat link, summary editing, maintenance status, manual
consolidation and an explicit clear-scope/clear-all flow. Clearing is scoped to
the selected profile and asks for confirmation.

Creating a profile stores a `memory_profiles` row and makes it selectable. The
UI does not yet expose a per-chat binding picker; bindings remain a backend/API
capability.

## Verification

Pre-publication check, 2026-12-12, on a merge with upstream `main` at
`b920e06356`: the two commands below passed 124 and 25 cases. A one-off probe
built databases with the branch's earlier schema v1 and v2 code and upgraded
them: stored rows unchanged, repeat initialization a no-op, no history backfill,
no replay of pre-upgrade turns, explicit relearning working. Browser and
frontend runs were not repeated.

Replay correction, 2026-12-11, from `studio/backend` with isolated Studio Python

```powershell
python -B -X utf8 -m pytest -p no:cacheprovider -q --tb=short tests/test_memory_v2.py tests/test_learned_memory.py tests/test_scheduled_tasks.py tests/test_chat_history_storage.py -k "memory_v2 or learned_memory or memory or remembered_facts or sizes_facts or fork_chat_thread"
python -B -X utf8 -m pytest -p no:cacheprovider -q --tb=short tests/multi_account -k "memory or completeness"
```

The focused suite passed 123 cases. The account selection passed 25 cases.
The two-chat fixture preserves the original mismatched tool wording and key.
It restarts before extraction. Other checks cover an intervening deletion
from a second connection, replay with alternate keys and wording, compound
facts, v2 upgrade, resync, forks and imports.

Signed-in local Qwen4 checks on synthetic copies covered Lumen → Zircon,
opt-out, forgetting and a separate Helix editor scenario. Repeated manual
consolidation, refresh and restart left neither subject in SQLite records,
Memory Manager, generated summary or ranked and legacy request context.
The pending pre-delete preference was skipped. A new Tools-off preference
was captured through dreaming. Two unrelated mirrored preferences survived.
A new explicit Helix request then produced one record visible in both paths.

### Earlier runs and benchmarks

The following measurements predate the replay correction. Runs overlap.

Backend (Studio Python, from `studio/backend`):

```powershell
python -m pytest tests/test_memory_v2.py tests/test_learned_memory.py -q
```

Result on 2026-12-10: **91 passed**. Covered: legacy migration, FTS scope
filtering, byte budgeting, `saved_here`, same-value/different-key records,
conflict protection and review, tombstone recreation, secret rejection,
extractor conservatism, operation validation, consolidation/expiry, dreaming
checkpointing, profile binding, read-only enforcement, profile ownership on
id-based routes, legacy mirroring on forget/clear, schema-version safety,
project-delete cleanup, pinned-first injection and deterministic ordering.

Multi-account isolation (Studio Python):

```powershell
python -m pytest tests/multi_account -q -k "memory or completeness"
```

Independent review ran all 1,382 collected cases on the original V2 commit.
After rerunning four setup-blocked cases in an equivalent writable test copy,
1,379 passed. The remaining cases failed on Windows symlink permissions, a
legacy auth database byte comparison reproduced on the baseline, and a
pre-memory warm-path assertion. All six object-route batches passed.

Frontend:

```powershell
cd studio/frontend
npm run typecheck
npm test
npm run build
```

`npm run typecheck` exit 0, `npm run build` exit 0, memory-specific tests 4/4.
Full `npm test`: **18,837 passed / 18,850 total, 11 skipped, 2 failed**. Both
failures are sparse-worktree baseline issues unrelated to memory: missing
`.github/workflows/model-catalog-network-check.yml` and missing
`unsloth_cli/_inference.py`.

## Performance

`python tests/bench_memory_v2.py <records>` on the Studio Python, one profile up
to 1k records and 4-7 profiles at 5k/10k, 100 lexical probes, 50 context blocks,
4096-byte budget:

| Records | Retrieval p95 | Context p95 | Top-3 | Top-5 | DB size |
|---:|---:|---:|---:|---:|---:|
| 100 | 1.23 ms | 3.65 ms | 0.92 | 0.96 | 0.18 MB |
| 500 | 1.96 ms | 9.01 ms | 1.00 | 1.00 | 0.45 MB |
| 1,000 | 2.38 ms | 10.85 ms | 1.00 | 1.00 | 0.77 MB |
| 5,000 | 2.71 ms | 11.82 ms | 1.00 | 1.00 | 3.41 MB |
| 10,000 | 6.24 ms | 23.77 ms | 1.00 | 1.00 | 6.68 MB |

The quality column is a controlled lexical probe: each query contains the
unique number of the fact it should retrieve. It measures ranking within this
synthetic corpus, not open-domain recall or LongMemEval/MemoryAgentBench
performance. The 100-record run misses the top slot for a few probes because
several generated sentences share the same template; top-5 stays 0.96.
Retrieval and context stay in single-digit/low-tens of milliseconds and the
4096-byte cap holds at every size (2,097-4,087 bytes). Repeated runs on the same
laptop vary by roughly 1.5x, so treat these as a local regression baseline.

## Live verification

Signed-in browser acceptance exposed a gap in the first implementation.
Qwen4 saved three keyed facts while the chat-persistence worker independently
saved the whole “Remember that …” sentence and a duplicate style preference.
The worker also took “This correction” and “About my dog” from the words
following “remember” in a correction and a forget request. Forgetting the
fictional dog by key purged the tool's two versions, but the older compound
record kept Atlas in active memory and the generated summary.

Durable chat runs now carry the admitted user-message ID into memory tool
writes. Capture accepts standalone statements and affirmative commands at
sentence boundaries. It splits a compound only when each clause is
independently supported. It reconciles equivalent active tool facts and
same-turn writes while still capturing supported clauses the tool missed.
For the supported plain or fictional dog-name wording, a correction can
replace the named slot using the old and new names from the statement.
When the saved turn explicitly corrects that slot, only the new value is
stored even if the tool includes a note naming the old value.

Forgetting this slot purges its keyed history and source-linked automatic
overlap, invalidates the generated summary, updates the Default legacy
mirror, and tombstones the known names for replay protection.
Verified unrelated clauses can stay as separate records. The regression
persists real chat messages, runs the Memory tool and maintenance in both
orders, and reopens the database from a fresh Python process. Check records,
summaries and injected context even when the tool reports success.

In the corrected signed-in run on Qwen4, the Atlas record was superseded by
Orion. After forgetting, the manager showed two active records and zero
archived records. The generated summary and legacy mirror contained only the
Python and concise-explanations preferences. Consolidation added zero facts.
After refreshing Studio and opening a fresh chat, Qwen4 recalled neither
name. An independent context check against that chat's database found neither
name in ranked retrieval or legacy fallback.

The historical harness sent synthetic conversations to a local `qwen4` server
and called Studio's memory functions directly. It used a temporary database.
Scenario H was deterministic. Scenario J combined parser checks and a request
to an unused port. No live generation was repeated during independent review.

| Scenario | Result |
|---|---|
| A. Recall across conversations | two synthetic facts injected and recalled verbatim |
| B. Correction | outdated handle replaced; old value gone |
| C. Pinned conflict | tool write refused, answer explains review path, conflict queued |
| D. Forget + dreaming + restart | forgotten fact absent after maintenance and a fresh harness process |
| E. Profile isolation | other-profile query returns UNKNOWN |
| F. Exact duplicate consolidation | exact duplicate archived, separate wording of the same preference remained active |
| G. Hypothetical/fictional rejection | no record created |
| H. Disabled memory | no tools offered, no retrieval, dreaming skipped |
| I. Irrelevant query | no facts injected |
| J. Malformed output / unavailable inference | handled without corrupting memory |

Evidence: `memory_acceptance.py` harness plus `evidence.json` in the temporary
`studio-memory-live` directory (not committed). The accept/reject parts of G, H
and J are deterministic backend checks; A-F and I include actual model
generation. This is a smoke campaign on one quantized local model, not proof of
universal extraction quality.

## Screenshots

All data in the screenshots is synthetic.

- `studio/memory-v2-screenshots/memory-manager.png` - manager overview, profile
  controls, add form and records.
- `studio/memory-v2-screenshots/memory-manager-records.png` - record list with
  pin, archive, edit, delete, source link.
- `studio/memory-v2-screenshots/memory-manager-review.png` - project scope with
  the conflict review panel.
- `studio/memory-v2-screenshots/memory-manager-dark.png` - dark theme.
- `studio/memory-v2-screenshots/memory-manager-mobile.png` - narrow viewport.

## Manual isolated run

```powershell
$env:UNSLOTH_STUDIO_HOME="$env:TEMP\studio-memory-home"
cd studio/backend
python run.py --port 8888 --frontend ..\frontend\dist --no-cloudflare
```

The first launch asks for an admin password; use a throwaway one. This serves
the production build, so no Vite dev server is needed. The dev server in this
worktree hits a duplicate-React resolution error, which is an environment issue,
not a memory change.

## Known limitations

- Rule-based extraction accepts a limited set of statements. After a deletion
  the same constraint applies to tool writes in that scope. Use Memory Manager
  for facts the parser cannot verify.
- Semantic contradiction detection is keyed/exact only. Paraphrased or
  near-duplicate facts can coexist beyond the deterministic wording recognized
  during capture. Ambiguous compounds stay in chat history. Embeddings rank
  retrieval and never authorize deletion or replacement.
- Chat forgetting requires a successful keyed Memory tool operation or a
  Memory Manager delete. The narrow dog-name rule handles verified
  source-linked capture and known variants. For verified compounds, unrelated
  clauses that cannot safely stay active are retained in a redacted archive
  for review. Older orphan compounds can require individual edits or deletion
  in the manager.
- User-edited memory summaries remain visible in the manager. Neither edited
  nor generated memory summaries are injected into inference. Recall uses
  scoped active records or the Default profile's legacy mirror. Historical
  chat messages can still contain the original facts and can supply them when
  continuing or searching that conversation.
- Model extraction remains probabilistic. The live campaign covers one local
  model and a fixed prompt set; results will vary by model and wording.
- `valid_from`/`valid_to` are stored, but the UI does not expose as-of queries.
- Persona bindings exist in the backend; the manager can create profiles, but
  binding a chat to a profile is not exposed in the UI yet.
- The worker is in-process and daemonized. A restart resumes from checkpoints,
  but there is no OS service supervision.
- Deletion is logical plus row-level purge; WAL, FTS segments and backups are
  outside the app's forensic guarantee.
