# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Source-text checks: importing pulls in the chat API."""

from __future__ import annotations

from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
FRONTEND = REPO / "studio/frontend/src/features/chat"
BACKEND = REPO / "studio/backend"
REPAIR = FRONTEND / "utils/repair-legacy-chat-titles.ts"
HOOK = FRONTEND / "hooks/use-chat-sidebar-items.ts"
STORAGE = FRONTEND / "utils/chat-history-storage.ts"


def _read(path: Path) -> str:
    return " ".join(path.read_text(encoding = "utf-8").split())


def test_the_repair_reads_its_own_messages_as_late_as_it_can():
    hook = _read(HOOK)
    assert "void repairLegacyChatTitles(threads).catch(() => undefined);" in hook

    repair = _read(REPAIR)
    assert "messages = await batchListChatMessages(ids);" in repair
    assert (
        "export function repairLegacyChatTitles( threads: ThreadRecord[], ): Promise<number> {"
        in repair
    )

    storage = _read(STORAGE)
    assert "messagesByThreadId" not in storage


def test_the_repair_reads_only_stored_messages():
    """Dexie keeps rows for deleted messages, so titles use only stored ones."""
    repair = _read(REPAIR)
    assert "listUnimportedChatMessages" not in repair
    assert "mergeMessagesById" not in repair
    assert "db.messages" not in repair


def test_an_emptied_chat_is_not_retried_for_the_session():
    repair = _read(REPAIR)
    assert "const withoutMessages = threadsMissingMessages(ids, messages);" in repair
    assert "if (withoutMessages.length > 0) {" in repair
    assert "imported = await listChatImportLedger();" in repair
    assert (
        "for (const id of threadsAwaitingImport(ids, messages, imported)) { attempted.delete(id); }"
        in repair
    )


def test_the_repair_never_creates_anything():
    repair = _read(REPAIR)
    assert 'from "./chat-history-storage"' not in repair
    assert "await updateChatThread( repair.threadId, { title: repair.title }," in repair


def test_the_next_page_is_scheduled_rather_than_waited_for():
    repair = _read(REPAIR)
    assert "if (hasMore) { setTimeout(" in repair
    assert "void repairLegacyChatTitles(rest)" in repair
    assert "REPAIR_PAGE_PAUSE_MS" in repair


def test_only_one_repair_pass_runs_at_a_time():
    repair = _read(REPAIR)
    assert "const serial = createSerialQueue();" in repair
    assert "return serial(() => runRepairPass(threads));" in repair


def test_a_rename_is_left_to_the_backend_guard():
    repair = _read(REPAIR)
    assert "listChatThreads" not in repair
    assert "repairsStillValid" not in repair
    assert "await runWithConcurrency(repairs, REPAIR_CONCURRENCY," in repair
    assert "expectedTitle: repair.previousTitle," in repair


def test_the_write_is_guarded_on_the_message_it_took_the_title_from():
    repair = _read(REPAIR)
    assert "expectedOpeningMessageId: repair.openingMessageId," in repair

    backend = (BACKEND / "routes/chat_history.py").read_text(encoding = "utf-8")
    assert "expectedOpeningMessageId: Optional[str] = None" in backend


def test_the_migration_stays_off_where_the_guard_is_not_enforced():
    """Backends predating expectedTitle drop it and write anyway."""
    repair = _read(REPAIR)
    assert "if (!(await backendEnforcesTitleGuard())) return 0;" in repair
    assert (
        "const probe = await resolveGuardProbe( advertisedThreadPatchGuards(), probeServedSchema, );"
        in repair
    )
    assert 'const response = await authFetch("/openapi.json");' in repair
    assert (
        "return readGuardProbe( response.ok, response.ok ? await response.json() : null, );"
        in repair
    )
    assert "if (!probe.settled) guardSupport = null;" in repair

    backend = (BACKEND / "routes/chat_history.py").read_text(encoding = "utf-8")
    assert "expectedTitle: Optional[str] = None" in backend


def test_a_failed_read_leaves_the_rows_retryable():
    repair = _read(REPAIR)
    assert (
        "} catch { // Nothing was decided, so let a later refresh try these again. for (const id of ids) attempted.delete(id); return 0; }"
        in repair
    )
