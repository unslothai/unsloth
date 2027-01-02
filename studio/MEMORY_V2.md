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
| Background work | none | durable queue, bounded batches, per-account workers, manual "Consolidate now" |
| UI | key/value editor | Memory manager: search, scope, profile, pin, archive, restore, edit, delete, summary, maintenance, clear |
| Privacy | account DB | same account DB, no remote embedding calls, memory off by default |

Selected facts are sent with the chat prompt to the active inference provider.
Facts are quoted and delimited as untrusted context. Prompt wording alone
cannot guarantee that a model ignores instructions in a stored fact.

Default-profile legacy entries stay readable and writable. Legacy writes and
their structured counterparts share a transaction. Other profiles give the
same tools and API a view of their own structured records.

## Files

- `backend/core/memory/store.py` - schema v5, migration, records, lifecycle,
  FTS5 retrieval, ranking, context budgeting, profiles, tombstones, audit.
- `backend/core/memory/extraction.py` - structured operation validation and
  conservative explicit-statement extraction.
- `backend/core/memory/dreaming.py` - queue, dedupe, expiry,
  consolidation, per-account workers.
- `backend/core/chat_memory.py` - existing facade; mirrors writes, uses V2
  context when retrieval is enabled. Legacy fallback is limited to the default
  profile. Other profiles use their own recent facts when ranking is disabled.
- `backend/routes/memory.py` - `/api/settings/memory/*` endpoints and the lifespan
  that starts and stops the workers. `routes/settings.py` only includes its router.
- `backend/routes/inference.py` - `connection_memory_window`, the context
  budget from upstream #22712, including Lemonade and Remote Unsloth.
- `frontend/src/features/settings/components/memory-manager-section.tsx` - UI.
- `frontend/src/features/settings/api/memory-manager.ts` - typed API client.
- `backend/tests/test_memory_v2.py` and `test_memory_v2_gates.py` cover lifecycle and privacy regressions.
- `backend/tests/bench_memory_v2.py` and `bench_memory_dreaming.py` measure retrieval and maintenance.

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
- `memory_checkpoints` - last captured turn per conversation (status only).
- `memory_pending` - durable capture queue: one row per admitted user turn
  (message ID, chat, profile, project, binding version, ready flag, attempts,
  retry time). No message text.
- `memory_dirty` - scopes whose records changed since their last maintenance.
- `memory_fts` - FTS5 external-content index over fact/key/category with
  insert/update/delete triggers.
- `memory_meta` - `schema_version` and migration flags.

`SCHEMA_VERSION = 5`. `ensure_schema()` upgrades v0-v4 databases in place. A
database stamped with a newer schema version is left untouched rather than
partially rewritten, so a downgraded Studio cannot corrupt a newer one. Memory
is then off (`unsupported_schema`) and chats and settings keep working.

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

Version 5 adds one trigger: changing a project's memory mode drops its queued
turns, so a queued turn never inherits broader consent.

Version 4 adds `memory_pending`, `memory_dirty`, an expiry index, the
admission and revocation triggers and `memory_conflicts.incumbent_revision`.
The upgrade canonicalizes empty personal project IDs to SQL NULL in records,
conflicts and tombstones. Project IDs and source epochs stay intact. Indexed
scope comparisons use `IS ?` for both personal and project rows. Project and
binding foreign keys also have leading indexes for cascading deletes.
One savepoint covers the upgrade. The version marker is written last. An
interrupted upgrade leaves the previous version and is retried. Upgrading never
queues existing chats; only turns saved afterwards with capture on are queued.

Version 3 adds one small table, two chat message triggers and a scope index.
No separate command, chat rewrite or history backfill is required. Existing
tombstones apply immediately. A missing source stamp counts as zero. Older
schema-aware builds refuse newer versions. Legacy-only builds can see the legacy table
but lack replay protection and cannot see structured-only records.

## Identity model

- **Account** is the authentication and security boundary. Every connection
  comes from the account-scoped `studio_db`, so one account cannot read another
  account's database.
- **Profile** is an organizational namespace inside an account (for example a
  persona or assistant character), not a second authenticated principal.
  Ownership is enforced server-side: id-based routes resolve the record and
  return 404 when it belongs to another profile, list/conflict/clear operations
  use the displayed profile, and a thread binding with
  `can_write=0` rejects writes with 403.
- **Scope** is `personal` or `project` inside a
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
A project-specific fact requires a live project. Without one, the extractor
skips the clause. The backend validates each operation before applying it.

Operations: `ADD`, `UPDATE`, `MERGE`, `SUPERSEDE`, `ARCHIVE`, `FORGET`,
`NO_ACTION`.

## Retrieval

1. Filter, with one timestamp per request on every read path (retrieval,
   context, summary, legacy blob, counts): scope, profile, `status='active'`,
   `valid_from <= now`, `valid_to > now`, `expires_at > now`, project and
   account ownership.
2. FTS5 candidate set with `bm25()`. If the index is missing or broken, an
   escaped literal term match over the same rows; a miss returns nothing.
   Small talk with no search terms injects only pinned and core facts.
3. If `memory_semantic_enabled` and the account's configured local
   SentenceTransformers model is already resident, encode with that model only.
   No load, download, warm-up, fallback, llama-server or connection backend is
   used; a model switched or unloaded mid-encode discards the result. Vectors
   must be one finite, nonzero row; a stored vector is compared only when its
   recorded model identity and size match the query's.
4. Reciprocal rank fusion: `1/(60+rank)` per retriever. Equal lexical scores
   share a rank, so cosine order separates them; remaining ties keep the
   lexical order, then record id.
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

## How dreaming works

Capture and maintenance share an account worker. Each has its own switch.
The master switch gates both. Neither needs model inference. Explicit
`update_memory` tool calls still require enabled memory, a permitted chat,
a writable profile and a current revision. Turning off automatic capture
leaves those tools available.

1. Saving an eligible user message inserts an ID into `memory_pending` in
   the same SQLite transaction. The chat request marks the turn ready.
   A request arriving first can leave a placeholder for the save trigger.
   Unmatched placeholders expire after an hour and unconfirmed saves after
   a day. Forks, imports, temporary chats and pre-upgrade history do not
   authorize replay.
2. The worker selects up to eight chats and 80 ready turns per tick. It
   checks the 250 ms target and foreground inference between units. One
   transaction can exceed that target. A capture unit handles up to ten
   turns in a chat. It rechecks admission, consent, binding, project and
   source epochs under the writer lock. Switching profiles suspends work
   for an unbound chat. Revoking capture or disabling a chat removes its
   admissions. Re-enabling only admits new evidence.
3. Each committed unit writes its records, checkpoint and queue removals
   together. Processing failures keep evidence queued. Retried turns wait
   1, 5, 30 and then 120 seconds. A busy writer can defer the tick. The
   durable queue determines remaining work, even with equal timestamps.
4. Dreaming visits dirty scopes and due expirations. It archives expired
   facts and combines exact automatic duplicates with matching key, hash,
   category, source chat and validity bounds. Pins, user edits, legacy
   rows and unresolved incumbents are excluded. Evidence stays on archived
   rows, with up to 32 distinct source IDs on the survivor. Summaries are
   generated on demand. User-edited summaries stay separate.
5. Startup resumes enabled workers for active accounts. Settings changes
   and account activation can restart them. Retirement, deactivation and
   shutdown stop them. A worker polls at most every 120 seconds when idle
   and can wake earlier for new work, retry or expiry. An unchanged tick
   performs no writes. Manual consolidation runs maintenance only for
   the displayed profile and selected scopes.

Capture reuses compact rows inside a transaction. A maximum of 4,096
normalizations can be reused within one account tick. No text cache survives
the tick. Explicit corrections invalidate the transaction's row cache.
Expiration updates the default legacy mirror once per affected batch.

## Forgetting and decay

- `forget` permanently deletes the row, writes a hash-only tombstone, purges
  related conflicts, proposals and generated summaries, and removes the fact from the legacy
  mirror when it belongs to the default profile.
- `suppress` keeps the row for audit but never retrieves it, and writes a
  tombstone. A suppressed proposal cannot be restored.
- `archive` keeps the row and hides it from retrieval; it is restorable.
- `superseded` keeps the old fact with `valid_to` and `superseded_by` for
  temporal queries.
- Expired temporary facts are archived by consolidation, not deleted.
- Decay affects ranking. Expiration controls archival.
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
  verify record ownership against the displayed profile and scope.
- Read-only enforcement is server-side in `_memory_target`, not only in the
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

Manager mutations carry `expected_account`, the displayed `profile`, optional
`thread_id`/`binding_version`, the record `revision` (or the summary
`updated_at`, or the conflict `incumbent_revision`). A moved binding, another
account or stale record revision returns 409. A read-only binding returns 403.
Every record route also returns 409 when the memory tables come from a newer
Studio. A new fact saved without a key gets one derived from its text, so the
project page, worktree copies and unranked recall list it.
Manager responses serialize binding and summary timestamps as decimal strings
to preserve nanosecond precision in browsers.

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

A "Manage memory" link opens the scope it was clicked in. Unsaved facts and
edits survive closing Settings. They are held in browser memory only, per
project, account and profile, and are dropped on sign-out.

Creating a profile stores a `memory_profiles` row and makes it selectable. The
UI does not yet expose a per-chat binding picker; bindings remain a backend/API
capability.

## Verification

The bounded backend run passed 277 tests, skipped two optional `usearch`
cases and failed four scheduled-budget fixtures (1,707 deselected).
Those fixtures used “Hi” to request all stored facts. They now use an explicit
recall question for the budget comparison. Small talk has a separate suppression
assertion. All six affected cases passed on rerun. The legacy fallback honors
the configured byte cap. Scheduled requests respect the smallest applicable
window. Lemonade and Remote Unsloth use upstream's self-hosted budget path.

An earlier 710-case run timed out after 578 results. A focused comparison
reproduced three failures on both trees. Two symlink tests lacked Windows
privilege 1314. The owner-read probe compared a Windows backslash path
against a forward-slash exclusion for the auth database. Normalizing only
the path in a separate synthetic probe passed login and legacy row checks.
The fourth failure exposed two missing foreign-key indexes, now covered by
the passing index test. Of the remaining 132 cases, 118 passed directly and
14 lacked an async runner. All 14 passed with AnyIO's asyncio backend.

The seven review fixes are covered by `test_memory_v2_gates.py` and
`frontend/tests/memory-manager.test.ts`.

| Finding | Verified behavior |
|---|---|
| M01 | Resident local model is pinned. Connection settings and a mid-encode switch cannot redirect memory text. |
| M02 | The displayed account, thread binding, profile, project and revisions travel with manager actions. Stale and read-only writes are rejected. |
| M03 | Save and execution both require consent. A revocation invalidates already selected evidence. |
| M04 | Fresh-process startup resumes enabled accounts. Repeated startup keeps a single worker. |
| M05 | Project-only clauses without a live project never fall back to personal storage. |
| M06 | Generic, ranked, pinned, core and legacy reads exclude expired, future and ended facts. |
| M07 | NumPy vectors persist and change cosine ranking. Wrong identities and stale writes are rejected. |

A signed-in headless Edge probe used a synthetic account and the TypeScript
manager client against authenticated Studio endpoints. A stale account returned
409. Two summary writes preserved nanosecond versions. Capture stayed off
with dreaming enabled. Clearing bound profile A preserved active profile B.
This exercised API behavior through a test page. Historical full UI and Qwen4
evidence is separate.

Synthetic databases from V1 `8108a10323`, V2 `2c46aa6c28` and V3 `2cd7c1c8f8`
passed V4 integrity, foreign-key, retention, admission and repeat-init checks.
An injected upgrade error rolled back before retry. NumPy testing used
deterministic vectors and network sentinels. No live embedding model was loaded.

The targeted frontend suite passed 40 tests. Typechecking, scoped ESLint
and Biome checks, the production build, Python lint and the pinned repository
formatter passed. A separate process restart and two-connection busy retry
also passed.

## Performance

Published e2c24e58f5, corrected 9b9bdae2d8 and WP5 ac86985963 used synthetic seed 7 on Windows 11, Ryzen 7 5800X, Python 3.13.11 and SQLite 3.50.4. Each size starts with one checkpointed conversation per 100 records and 100 messages per conversation. Only the first four rows vary size. Remaining rows use 1,000 records. Each cell is the median of three fresh copies after one warmup. The SQL trace used another copy. Three samples cannot support a reliable p95.

| Median wall time (ms) | Published | Corrected | WP5 |
|---|---:|---:|---:|
| 32 turns at 100 records | 116.01 | 195.82 | 310.92 |
| 32 turns at 1,000 records | 304.06 | 315.35 | 302.08 |
| 32 turns at 10,000 records | 319.24 | 477.57 | 236.33 |
| 32 turns at 50,000 records | 690.95 | 701.42 | 325.35 |
| Warm idle | 5.09 | 2.08 | 2.95 |
| One new chat | 138.66 | 214.65 | 230.00 |
| Two chats, eight turns | 159.08 | 311.36 | 264.27 |
| 24 duplicate pairs | 127.83 | 160.17 | 160.92 |
| 100 expired, no chat | 125.79 | 135.63 | 222.60 |
| 100 expired plus one turn | 141.77 | 181.64 | 165.18 |
| Replay after forget | 133.70 | 136.73 | 265.06 |
| Reopen checkpoint | 21.09 | 15.28 | 15.14 |
| Lexical retrieval | 5.18 | 4.33 | 3.17 |
| Context assembly | 16.54 | 5.77 | 7.45 |
| Concurrent chat write | 110.48 | 1500.74 | 1437.37 |

At 1,000 records, the 32-turn run processed eight chats, added 24 facts and emptied the queue. The SQL trace went from 701 to 675 statements. Queries referencing `memory_records` returned 13,525 rows before WP5 and 8,157 after (39.7% fewer). This counter includes aggregates and excludes internal SQLite scans. Unchanged WP5 maintenance issued nine traced statements and no DML.

A separate warm WAL test alternated corrected and WP5 code on restored 1,000-record fixtures. With one warmup and six measurements per state, median 32-turn time fell from 102.20 to 55.90 ms (45.3% lower). Eight turns fell from 31.14 to 24.74 ms. One new conversation rose from 13.76 to 21.68 ms. These are noisy desktop measurements.

Timing covers maintenance through drain. Seeding and message admission were separate. Reopen measures worker recovery after reopening and warming the connection, excluding application startup. Retrieval and 2,048-byte context assembly were timed separately. No extra inference or tokens were required. Concurrent write timing includes a 1.05 s retry wait when a chat writer wins. Runs shared a busy disk. Published idle expiry left 100 due records active while V4 archived all 100 and retained both conflict entries. Those timings represent different work.

All 48 corrected and optimized workload pairs agreed on the recorded state checks. They included record and evidence digests, checkpoints, tombstones, active and conflict counts, ranked IDs and packed context. These synthetic tests cannot establish universal forgetting or real-world personalization.

## Historical live verification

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

The accept/reject parts of G, H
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

## Staying mergeable with upstream

Memory code lives in its own files. Upstream files hold only these hooks:

| Upstream file | What memory adds |
|---|---|
| `backend/routes/settings.py` | includes `routes/memory.py`; profile fields on the learned-memory routes |
| `backend/storage/studio_db.py` | three calls: `prepare_database`, and `mark_copied_history` after an import and a fork |
| `backend/storage/db_repair.py` | leaves the search index out of a repair; `prepare_database` builds it again |
| `backend/core/chat_memory.py` | the real overlap: profiles, ranked context and the structured mirror |
| `backend/core/rag/embeddings.py` | `encode_resident_local`, which needs that module's private locks |
| `backend/routes/accounts.py`, `core/training/account_jobs.py` | start or stop the account's worker |
| `backend/core/inference/chat_generation_runs.py` | passes the saved user turn's ID to the completion |
| `backend/tests/test_inference_key_saved_memory.py` | asks about the fact, since ranked recall leaves out unrelated ones |
| `frontend/.../personalization-tab.tsx`, `chat-memory-section.tsx`, `settings-search.ts` | mounts and indexes the manager |

`backend/main.py` needs no change: FastAPI runs the router's lifespan with the
app's. Rules that keep it this way:

1. Put new behaviour in `core/memory/`, `routes/memory.py` or the manager. Add a
   call, not logic, to an upstream file.
2. Place a call between two code lines, never beside a comment. Upstream rewrites
   comments in bulk (#26730, #26731), and that caused three of the four conflicts of
   2026-12-25. The fourth was two lists that both grew at the end (#26702).
3. Do not reword, reformat or restore upstream lines.

### Sync procedure

Check first. Neither command changes the branch or the working tree:

```bash
git fetch origin main
git merge-tree --write-tree --name-only HEAD origin/main   # exit 1 and a file list: conflicts
git log --oneline HEAD..origin/main -- studio/backend/core/chat_memory.py \
  studio/backend/storage/studio_db.py studio/backend/routes/settings.py \
  studio/backend/core/rag/embeddings.py studio/frontend/src/features/settings
```

Read the second list even when there is no conflict: a clean merge can still
change behaviour that memory relies on. Then:

1. Once per clone: `git config rerere.enabled true`, `git config rerere.autoupdate
   false` and `git config merge.conflictStyle zdiff3`. rerere then replays a known
   resolution but leaves the file unstaged for review.
2. `git merge origin/main`. Resolve by intent and read `git diff` before staging. If
   both sides changed the logic of `chat_memory.py`, ask its upstream author.
   A new access rule there must also cover `admit_turn`, which starts capture:
   upstream has no such path, so keeping both sides (#26991) would have left it open.
3. Confirm that the hooks above are the only differences:
   `git diff --stat origin/main -- studio/backend studio/frontend/src`.
4. Run the tests in [Verification](#verification) and push without force. Include
   `tests/test_db_repair.py`: every `studio.db` now holds the memory tables, so code
   that walks the whole database meets them too.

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
- The worker is in-process and daemonized. A restart resumes queued work.
  There is no OS service supervision.
- Deletion is logical plus row-level purge; WAL, FTS segments and backups are
  outside the app's forensic guarantee.

Implementation, review, tests and documentation used AI assistance under human direction.
