# Proposed PR: Native Memory V2

## Title

`Studio: structured local memory, bounded retrieval and resumable consolidation`

Do not open this PR without explicit maintainer-owner approval. Branch:
`feat/native-memory-v2`.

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

- Structured `memory_records` in the same account `studio.db`, schema version 2.
- FTS5 external-content index with triggers; BM25 retrieval.
- Optional reciprocal-rank fusion with the existing RAG embedder, only when it
  is already loaded locally. Remote embedders are not used for memory.
- Pinned-first, byte-budgeted context assembly inside the existing
  `<remembered_facts>` wrapper.
- Tombstones (hash only), conflicts, summaries, profiles, bindings, bounded
  audit events and dreaming checkpoints as sibling tables.
- Legacy `learned_memory` stays authoritative for compatibility: migration is
  one-shot and every legacy write is mirrored in the same transaction.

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

### 6. Privacy, deletion and isolation

- **Account** is the authentication boundary; **profile** is an organizational
  namespace inside it, not a second login.
- Id-based routes verify record ownership; list/conflict/clear are scoped to the
  active profile; `can_write=0` bindings are enforced server-side with 403.
- Forget/clear purge related conflicts, proposals and summaries, write hash-only
  tombstones and mirror the default-profile legacy blob, so fallback cannot
  resurrect a deleted fact.
- Secrets are rejected before persistence, including summaries.
- Remembered text is escaped and treated as data, never instructions.
- Logical forgetting is implemented; WAL, FTS shadow pages, backups and
  snapshots are outside the app's guarantee. No forensic erase is claimed.

### 7. Migration and compatibility

`ensure_schema()` is idempotent: create tables, import legacy rows once, stamp
`schema_version=2`. Newer schema versions are left untouched. Downgrade keeps
the legacy table and its data; V2-only records are not visible to old builds.
No external migration step or dependency is added.

### 8. Local inference

Lexical memory needs no model and no VRAM. Semantic fusion is opt-in and only
uses an embedder that is already loaded. No mandatory network access, no model
download, no paid dependency. `_connection_memory_window` in
`routes/inference.py` mirrors upstream PR #22712 so memory context respects the
connection budget; drop that hunk if #22712 lands first.

### 9. Performance

Local benchmark, 4096-byte budget, p95:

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

- `pytest tests/test_memory_v2.py tests/test_learned_memory.py -q` -> **91
  passed**.
- Memory multi-account subset -> **27 passed** after adding
  `tests/multi_account/factories_memory.py`.
- `npm run typecheck`, `npm run build`, memory frontend tests -> pass.
- Full frontend suite: 18,837/18,850, 11 skipped, 2 failures caused by missing
  files in this sparse worktree (`.github/workflows/model-catalog-network-check.yml`,
  `unsloth_cli/_inference.py`), unrelated to memory.
- `ruff check` and `git diff --check` clean.

### 11. Live-model evidence

Ten scenarios (A-J) on a local quantized `qwen4` via `127.0.0.1:8090`, isolated
`UNSLOTH_STUDIO_HOME`, synthetic facts: recall, correction, pinned conflict,
forget + dreaming + restart, profile isolation, exact duplicate consolidation,
hypothetical rejection, disabled behavior, irrelevant-query suppression,
malformed/unavailable inference. All passed. G/H/J include deterministic backend
checks; the rest include real generation. Smoke-level evidence on one model, not
a guarantee across models.

### 12. Screenshots

`studio/memory-v2-screenshots/`: overview, records, conflict review, dark and
mobile. All content synthetic.

### 13. Known limitations

- Rule-based background extraction is conservative; richer capture stays
  tool-driven.
- Contradiction detection is keyed/exact; paraphrased near-duplicates can
  coexist. Embeddings rank, never delete.
- Extraction is probabilistic; model/prompt variation changes results.
- Temporal `valid_from`/`valid_to` exist but no as-of UI.
- Profiles can be created in the manager; chat-to-profile binding is backend/API
  only.
- In-process daemon worker; no OS supervision.
- No forensic erasure guarantee (WAL/backups).

### 14. Overlapping upstream work

- #16906 (bounded memory) is merged and preserved.
- #22697 edits the memory `offer()` path; this branch keeps the same call shape
  but adds conflict handling, so expect a small merge decision there.
- #22712 edits the connection memory budget; `_connection_memory_window` here
  mirrors it and should be dropped if #22712 merges first.
- No dependency on #22530 or #22531. This branch applies alone.

### 15. AI assistance

Implementation, audits, tests and documentation were produced with substantial
AI assistance under human direction and review. Review the diff as you would any
generated code; the deterministic tests and the isolation checks are the
authoritative evidence.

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

## Not included

No PR is open, no branch was pushed, and the provider/GenUI worktrees are
untouched.
