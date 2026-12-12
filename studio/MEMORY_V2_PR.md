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

- Structured `memory_records` in the same account `studio.db`, schema version 3.
- FTS5 external-content index with triggers; BM25 retrieval.
- Optional reciprocal-rank fusion with the existing RAG embedder, only when it
  is already loaded locally. Remote embedders are not used for memory.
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
reviewable conflict. Dreaming is optional, off by default, checkpoints per
conversation, commits one conversation at a time, runs per account under a
lock, and makes no model call. It handles expiry, dedupe, same-key
supersession and summary refresh.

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
- Id-based routes verify record ownership; list/conflict/clear are scoped to the
  active profile; `can_write=0` bindings are enforced server-side with 403.
- Forget/clear purge related conflicts, proposals and summaries, write hash-only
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

`ensure_schema()` imports legacy rows once. Schema v3 adds a source epoch
table, two triggers and an index without backfilling chat history. Missing
stamps count as zero. Pruned message IDs retain a zero marker to prevent
replay on resync. Older version-aware builds refuse v3. Legacy-only builds
can read the mirror but lack replay protection. No external migration step.

### 8. Local inference

Lexical memory needs no model and no VRAM. Semantic fusion is opt-in and only
uses an embedder that is already loaded. No mandatory network access, no model
download, no paid dependency. `_connection_memory_window` in
`routes/inference.py` is adapted from an earlier revision of upstream PR #22712
so memory context respects the connection budget; prefer that PR's version if
it lands first.

### 9. Performance

Earlier local benchmark before the replay correction, 4096-byte budget, p95:

| Records | Retrieval | Context |
|---:|---:|---:|
| 100 | 1.23 ms | 3.65 ms |
| 500 | 1.96 ms | 9.01 ms |
| 1,000 | 2.38 ms | 10.85 ms |
| 5,000 | 2.71 ms | 11.82 ms |
| 10,000 | 6.24 ms | 23.77 ms |

DB 0.18-6.68 MB; controlled top-5 probe 0.96-1.00. This is a synthetic ranking
probe, not a LongMemEval claim. No measured claim is made about end-to-end
inference time.

### 10. Deterministic tests

Before publication, on a merge of this branch into upstream `main` at
`b920e06356`: 124 focused backend tests and 25 account tests passed, and scoped
Ruff was clean. Databases created by the branch's earlier schema v1 and v2 code
upgraded to v3 with stored rows unchanged, repeat initialization a no-op, no
history backfill, no replay of pre-upgrade turns, and explicit relearning
working. The signed-in browser and frontend runs below were not repeated.

On the replay correction, 123 focused backend tests passed across memory,
scheduled context and chat forks. The account selection passed 25 tests.
Commands and signed-in results are in `studio/MEMORY_V2.md`.

Earlier evidence follows. These runs overlap and predate the replay fix.

- `pytest tests/test_memory_v2.py tests/test_learned_memory.py -q` -> **91
  passed**.
- Memory multi-account subset -> **27 passed** after adding
  `tests/multi_account/factories_memory.py`.
- Independent review on the original V2 commit ran all 1,382 account cases.
  After rerunning four setup-blocked cases, 1,379 passed. The three remaining
  failures involved Windows symlinks, the legacy auth byte comparison and a
  pre-memory warm-path expectation. All six object-route batches passed.
- Follow-up verification -> **107 passed** for memory lifecycle, scheduled
  memory and direct inference passthrough, including the new regressions.
- `npm run typecheck`, `npm run build`, memory frontend tests -> pass.
- Full frontend suite: 18,837/18,850, 11 skipped, 2 failures caused by missing
  files in this sparse worktree (`.github/workflows/model-catalog-network-check.yml`,
  `unsloth_cli/_inference.py`), unrelated to memory.
- `ruff check` and `git diff --check` clean.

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
- Lemonade and Remote Unsloth connections without a catalogued window are sized
  like hosted ones, so a large saved memory can take too much of a small served
  window.
- Selected facts travel with prompts sent to the configured inference provider.
  Quoting and delimiters reduce prompt-injection risk. Model compliance varies.

### 14. Overlapping upstream work

- #16906 (bounded memory) is merged and preserved.
- #22697 merged upstream with explicit project memory scope guidance. Preserve
  that guidance when integrating `offer()`.
- #22712 (open) edits the connection memory budget; see section 8.
- No dependency on #22530 or #22531. This branch applies alone.

### 15. AI assistance

Implementation, audits, tests and documentation were produced with substantial
AI assistance under human direction. The independent reviews mentioned above
were also AI-assisted. Review the diff as you would any generated code; the
deterministic tests and the isolation checks are the authoritative evidence.

## Test plan (reviewer)

```powershell
cd studio/backend
python -m pytest tests/test_memory_v2.py tests/test_learned_memory.py -q
python -m pytest tests/multi_account -q -k "memory or completeness"
python tests/bench_memory_v2.py 1000

cd ../frontend
npm run typecheck
npm test -- memory
npm run build
```
