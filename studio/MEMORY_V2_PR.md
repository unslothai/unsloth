# Proposed PR: Native Memory V2

## Title

`Studio: add structured local memory, bounded retrieval and resumable consolidation`

## Body

### What

Extends the shipped learned-memory system (`core/chat_memory.py`, `learned_memory`) instead of adding a second store:

- Structured `memory_records` in the same account SQLite database, with scope, profile, category, key, fact, source chat/message IDs, confidence, importance, pin, temporal validity and revision.
- FTS5/BM25 retrieval with optional RRF fusion against the existing RAG embedder. Lexical retrieval needs no model and no extra VRAM.
- Strict byte-budgeted context injection; core/pinned facts stay compact and stable. Legacy `<remembered_facts>` behavior is preserved.
- Lifecycle: ADD, UPDATE, MERGE, SUPERSEDE, ARCHIVE, FORGET, NO_ACTION. Pinned/user-edited facts are never overwritten silently; conflicts are queued for review.
- Tombstones stop automatic recreation after deletion. Archival, supersession and permanent deletion are distinct.
- Resumable dreaming worker with per-conversation checkpoints, bounded batches, cancellation, expiry, dedupe, consolidation and summary refresh. No model call is required.
- Memory manager UI: search, scope/profile selection, pin, archive, edit, delete, source chat link, summary editor, maintenance status, manual consolidation, context budget, clear scope/all.
- Legacy entries are migrated once and every legacy write is mirrored in the same transaction, so existing tool calls and tests keep working.

### Why

Issue #16769 asks for automatic capture, shared persona profiles, a manager UI and efficient local storage. Upstream already shipped bounded memory (#16906); this fills the remaining gaps without a new service, a mandatory LLM or cloud calls.

### Safety

- Account-scoped DB, backend-owned project/profile checks, read-only thread bindings.
- Remembered text is data, never instructions; wrapper tags are neutralized.
- Credentials, prompt injection, hypotheticals and third-party claims are rejected by the deterministic extractor.
- Temporary chats neither read nor write persistent memory.
- No mandatory network access; embeddings are opt-in and only used when already loaded.

### Test plan

- `python -m pytest tests/test_learned_memory.py tests/test_memory_v2.py -q` -> 67 passed.
- `python tests/bench_memory_v2.py` -> 500 facts, lexical p95 2.18 ms, context p95 12.63 ms, 4096-byte cap.
- `npm run typecheck`, `npm test -- memory-manager`, `npm run build`.
- Live isolated Studio + Vite run: screenshots in `studio/memory-v2-screenshots/`.

### Known limitations

- Rule-based background extraction is conservative; richer capture remains tool-driven.
- Semantic contradiction detection is keyed/exact; embeddings only rank.
- Persona bindings are backend-ready but the persona UI does not expose a picker yet.
- WAL/backup retention is outside the app's deletion guarantee.

### Not included

No PR was opened. The branch is `feat/native-memory-v2`; existing provider/GenUI PR worktrees were not touched.
