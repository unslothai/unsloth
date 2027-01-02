# PR description: Native Memory V2

## Title

`feat(studio): Native Memory V2 with structured recall, profiles and memory management`

## Body

### 1. Problem

Studio's learned memory is a 2 KiB JSON blob per scope. It stores text but has no
provenance, temporal validity, conflict handling or scale strategy, and it
injects entries by recency. Issue #16769 asks for automatic capture, shared
persona profiles, a manager UI and efficient local storage. Upstream already
shipped bounded memory (#16906); this branch fills the remaining gaps without a
new service, a mandatory LLM or a cloud call.

### 2. Existing learned-memory limitations

- One flat key/value blob; no per-fact status, source or revision per record.
- Deleted facts can be re-added by the next automatic write; no tombstone.
- No conflict concept: a new value overwrites a user-pinned one.
- Recency-only selection; no relevance ranking or byte-bounded packing.
- Persona/profile separation does not exist.
- No background consolidation, no resumable state.

### 3. Architecture

- Structured `memory_records` in the same account `studio.db`, schema version 5.
- FTS5 external-content index with triggers; BM25 retrieval.
- Optional reciprocal-rank fusion with the existing RAG embedder, only with the
  resident local SentenceTransformers model. Remote embedders are not used for memory.
- Pinned-first, byte-budgeted context assembly inside the existing
  `<remembered_facts>` wrapper.
- Tombstones (hash only), conflicts, summaries, profiles, bindings, bounded
  audit events and dreaming checkpoints as sibling tables.
- The default profile keeps a transactional `learned_memory` mirror for
  compatibility. Migration is one-shot. Other profiles use structured storage.

### 4. User-facing improvements

Memory manager in Settings > Personalization: search, scope and profile
selection, profile creation, pin/unpin, archive/restore, edit, delete, source
chat link, summary editor, maintenance status, manual consolidation, clear
scope/all. Disabled and temporary chats behave as before.

### 5. Lifecycle and dreaming

ADD, UPDATE, MERGE, SUPERSEDE, ARCHIVE, FORGET, NO_ACTION. Pinned or
user-edited facts are never overwritten silently; the proposal becomes a
reviewable conflict. Automatic capture and dreaming are separate opt-ins.
SQLite queues eligible saved user turns transactionally and correlates them
with chat requests. Workers resume per account, targeting eight chats, 80
turns and 250 ms per tick. The deadline is cooperative. Up to ten turns commit
together per chat with checkpoints and acknowledgements. Failures retry.
Dreaming archives due records and consolidates exact automatic duplicates in
dirty scopes. Manual consolidation never extracts chat history. Neither
background task makes a model call.

Signed-in Qwen4 testing found a second capture path could save a whole
compound even after individual tool writes. An unanchored “remember” match
also saved fragments of correction and forget requests. Capture now parses
standalone declarations and safe compound clauses, reconciles tool writes
using durable user-message provenance, and leaves ambiguous clauses in the
conversation. The browser regression covers correction, forgetting,
consolidation and recall in a new conversation. Deterministic coverage also
exercises delayed capture, unsuccessful or unavailable tools, and a fresh
process.

The earlier signed-in Qwen4 replay finished with two active preferences, zero
archived records, and zero new facts from consolidation. The browser summary,
both memory context paths, and Qwen4's reply in a fresh chat excluded the
forgotten names.

A later two-chat test found that first-time extraction after deletion could
recreate a fact with different wording and a new key. Hashes alone missed it.
The fix checks the source message's deletion epoch at write time. Signed-in
Qwen4 reruns with a fictional dog and a preferred editor verified SQLite,
Memory Manager, summary and both request context paths after repeated
consolidation and restart. A fresh Tools-off statement saved automatically.
An explicit new request restored only the editor preference.

### 6. Privacy, deletion and isolation

- **Account** is the authentication boundary; **profile** is an organizational
  namespace inside it, not a second login.
- Manager requests carry the displayed account, profile, binding version and
  applicable project and revision. Routes enforce ownership and
  return 403 for writes through read-only bindings.
- Forget/clear purge related conflicts, proposals and generated summaries, write hash-only
  tombstones and remove matching default-profile legacy entries.
- After deletion, automatic writes require current user sources in the
  affected account, profile and personal or project scope. SQLite checks
  source epochs and applies changes in the same transaction. Pending old
  statements, including unrelated ones, can be skipped. Independently saved
  preferences remain. A new declaration must match deterministic extraction.
  An exact tombstone also requires an explicit request, supported correction
  or manual edit. Existing orphan aliases may need individual removal.
- In the reproduced dog-name case, forgetting also covers recognized keyed
  history and source-linked automatic overlap while retaining the unrelated
  programming-language and response-style preferences. Other paraphrases
  may need explicit review. User-edited summaries and chat history are outside
  automatic cleanup.
- Recognized secret patterns are rejected before persistence, including
  summaries. Pattern matching will not catch every secret.
- Remembered text is escaped and delimited as untrusted data. Model compliance
  can vary.
- Logical forgetting is implemented; WAL, FTS shadow pages, backups and
  snapshots are outside the app's guarantee. No forensic erase is claimed.

### 7. Migration and compatibility

V4 upgrades V1–V3 in a savepoint and preserves source epochs. It adds a
durable queue, dirty scopes, expiry and foreign-key indexes, consent triggers
and the incumbent revision for conflicts. Empty personal project IDs become
NULL. Existing chats lack reliable capture consent and are never backfilled.
V5 drops queued turns when a project's memory mode changes. A build older than
the stored version turns memory off and leaves chats and settings working.

### 8. Local inference

Lexical retrieval needs no model. Semantic reranking accepts finite, nonzero
NumPy vectors from the resident local SentenceTransformers model only. It
checks identity and dimensions. No load or remote fallback occurs.
Upstream #22712 supplies connection budgeting including the self-hosted
Lemonade and Remote Unsloth paths.

### 9. Performance

Synthetic SQLite maintenance through drain, one warmup and three timed copies per case. Rows use 1,000 records unless labeled. The full methodology and workload definitions are in [MEMORY_V2.md](MEMORY_V2.md#performance).

| Median wall time (ms) | Published | Corrected | WP5 |
|---|---:|---:|---:|
| 32 turns at 1,000 records | 304.06 | 315.35 | 302.08 |
| 32 turns at 50,000 records | 690.95 | 701.42 | 325.35 |
| Warm idle | 5.09 | 2.08 | 2.95 |
| One new chat | 138.66 | 214.65 | 230.00 |
| Two chats, eight turns | 159.08 | 311.36 | 264.27 |
| 100 expired, no chat | 125.79 | 135.63 | 222.60 |
| Concurrent chat write | 110.48 | 1500.74 | 1437.37 |

A separate warm WAL test alternated corrected and WP5 code on restored 1,000-record fixtures. With one warmup and six measurements per state, median 32-turn time fell from 102.20 to 55.90 ms (45.3% lower). Eight turns fell from 31.14 to 24.74 ms. One new conversation rose from 13.76 to 21.68 ms. These are noisy desktop measurements.

The 100-expiration idle case left due facts active on the published branch. V4 archived all 100. Concurrent measurements include retry delay. No additional inference was required.

### 10. Verification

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

### 11. Live-model evidence

Historical smoke evidence used synthetic facts, a local quantized `qwen4` model
and direct calls to Studio memory functions. Model responses covered recall,
correction, pinned conflict, forgetting, profile separation and fictional or
hypothetical prompts. Forgetting was checked again after maintenance in a fresh
harness process. The exact duplicate was archived and a separately worded fact
remained active. An unrelated query included only the pinned fact. Disabled
memory and malformed payloads were checked deterministically. An unavailable
endpoint was simulated using an unused port. Independent review reused the
recorded generations.

### 12. Screenshots

`studio/memory-v2-screenshots/`: overview, records, conflict review, dark and
mobile. All content synthetic.

### 13. Known limitations

- Rule-based background extraction is conservative; richer capture stays
  tool-driven.
- Contradiction detection is keyed/exact; paraphrased near-duplicates can
  coexist. Embeddings rank, never delete.
- Tool proposals vary by model and prompt. Background extraction is deterministic.
- Temporal `valid_from`/`valid_to` exist but no as-of UI.
- Profiles can be created in the manager; chat-to-profile binding is backend/API
  only.
- In-process daemon worker; no OS supervision.
- No forensic erasure guarantee (WAL/backups).
- Semantic memory falls back to lexical ranking without a compatible resident model.

- Selected facts travel with prompts sent to the configured inference provider.
  Quoting and delimiters reduce prompt-injection risk. Model compliance varies.

### 14. Upstream integration

The branch includes #16906, project scope guidance from #22697 and the
connection memory budget from #22712.

Memory routes and the worker lifespan are in `routes/memory.py`. `main.py` is
unchanged, and `settings.py` and `studio_db.py` hold only small hooks. The hook
list, the rules behind it and the sync procedure are in
[MEMORY_V2.md](MEMORY_V2.md#staying-mergeable-with-upstream).

### 15. AI assistance

Implementation, audits, tests and documentation were produced with substantial
AI assistance under human direction. The independent reviews mentioned above
were also AI-assisted. Review the diff as you would any generated code; the
deterministic tests and the isolation checks are the authoritative evidence.

## Test plan (reviewer)

```powershell
cd studio/backend
python -m pytest tests/test_memory_v2.py tests/test_memory_v2_gates.py tests/test_learned_memory.py -q
python -m pytest tests/multi_account -q -k "memory or completeness"
python tests/bench_memory_dreaming.py --label review --work ./synthetic --out review.json --sizes 1000

cd ../frontend
npm run typecheck
node --experimental-strip-types --test tests/memory-manager.test.ts tests/memory-manager-drafts.test.ts tests/context-memory.test.ts tests/learned-memory-draft.test.ts
npm run build
```
