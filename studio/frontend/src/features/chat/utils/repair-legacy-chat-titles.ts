// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import {
  advertisedThreadPatchGuards,
  batchListChatMessages,
  listChatImportLedger,
  updateChatThread,
} from "../api/chat-api";
import type { MessageRecord, ThreadRecord } from "../types";
import {
  planLegacyTitleRepairs,
  selectLegacyRepairPage,
  threadsAwaitingImport,
  threadsMissingMessages,
} from "./chat-title";
import {
  type GuardProbe,
  readGuardProbe,
  resolveGuardProbe,
} from "./openapi-support";
import { runWithConcurrency } from "./run-with-concurrency";
import { createSerialQueue } from "./serial-queue";

const attempted = new Set<string>();

const REPAIR_PER_PASS = 100;

const REPAIR_CONCURRENCY = 4;

const REPAIR_PAGE_PAUSE_MS = 500;

const serial = createSerialQueue();

let guardSupport: Promise<boolean> | null = null;

/** A probing patch could be applied by an old backend. */
async function probeServedSchema(): Promise<GuardProbe> {
  try {
    const response = await authFetch("/openapi.json");
    return readGuardProbe(
      response.ok,
      response.ok ? await response.json() : null,
    );
  } catch {
    return { supported: false, settled: false };
  }
}

function backendEnforcesTitleGuard(): Promise<boolean> {
  guardSupport ??= (async () => {
    const probe = await resolveGuardProbe(
      advertisedThreadPatchGuards(),
      probeServedSchema,
    );
    if (!probe.settled) guardSupport = null;
    return probe.supported;
  })();
  return guardSupport;
}

export function repairLegacyChatTitles(
  threads: ThreadRecord[],
): Promise<number> {
  return serial(() => runRepairPass(threads));
}

async function runRepairPass(threads: ThreadRecord[]): Promise<number> {
  if (!(await backendEnforcesTitleGuard())) return 0;

  const { candidates, rest, hasMore } = selectLegacyRepairPage(
    threads,
    attempted,
    REPAIR_PER_PASS,
  );
  if (candidates.length === 0) return 0;
  const ids = candidates.map((thread) => thread.id);
  for (const id of ids) attempted.add(id);

  let messages: Map<string, MessageRecord[]>;
  try {
    messages = await batchListChatMessages(ids);
  } catch {
    // Nothing was decided, so let a later refresh try these again.
    for (const id of ids) attempted.delete(id);
    return 0;
  }

  // Not Dexie: pruned rows could resurrect a deleted prompt.
  const repairs = planLegacyTitleRepairs(candidates, messages);

  const withoutMessages = threadsMissingMessages(ids, messages);
  if (withoutMessages.length > 0) {
    let imported = new Set<string>();
    try {
      imported = await listChatImportLedger();
    } catch {
      // Undecided, so keep every one of them retryable.
    }
    for (const id of threadsAwaitingImport(ids, messages, imported)) {
      attempted.delete(id);
    }
  }

  let repaired = 0;
  await runWithConcurrency(repairs, REPAIR_CONCURRENCY, async (repair) => {
    try {
      // updateStoredChatThread would re-import deleted threads.
      await updateChatThread(
        repair.threadId,
        { title: repair.title },
        {
          expectedTitle: repair.previousTitle,
          expectedOpeningMessageId: repair.openingMessageId,
        },
      );
      repaired += 1;
    } catch {
      attempted.delete(repair.threadId);
    }
  });

  if (hasMore) {
    setTimeout(() => {
      void repairLegacyChatTitles(rest).catch(() => undefined);
    }, REPAIR_PAGE_PAUSE_MS);
  }
  return repaired;
}
