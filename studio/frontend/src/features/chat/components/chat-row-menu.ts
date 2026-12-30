// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sandboxHasFiles } from "@/components/assistant-ui/sandbox-reveal";
import { toast } from "@/lib/toast";

import {
  CONVERSATION_MARKDOWN_FORMAT,
  CONVERSATION_MARKDOWN_LABEL,
} from "../utils/conversation-markdown";
import {
  CONVERSATION_HTML_FORMAT,
  CONVERSATION_HTML_LABEL,
  CONVERSATION_PDF_FORMAT,
  CONVERSATION_PDF_LABEL,
} from "../utils/conversation-html-format";
import { allRecordedSandboxSessionIds } from "../utils/recorded-sandbox-session";
import { liveThreadBranch } from "../utils/live-thread-head";
import {
  forkChatThread,
  getInferenceStatus,
  streamChatCompletions,
  updateChatThread,
} from "../api/chat-api";
import { parseExternalModelId } from "../external-providers";
import { livePages } from "../live/live-pages";
import { mayHoldLive } from "../live/live-word";
import { disposableTimeoutSignal } from "../../hub/lib/abort-signals";
import { normalizeModelIdentity } from "../../hub/lib/model-identity";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { settleThreadScopedSettingsForCopy } from "../stores/compare-settings-store";
import type { SidebarItem } from "../hooks/use-chat-sidebar-items";
import {
  getStoredChatThread,
  listStoredChatMessages,
  listStoredChatThreads,
} from "../utils/chat-history-storage";
import type { MessageRecord } from "../types";
import { savedBranchHead } from "../utils/branch-head";
import { orderByParentChain } from "../utils/message-order";
import {
  buildTitleRefreshRequest,
  heuristicChatTitle,
  isClaudeAgentCheckpoint,
  refreshTitleSources,
  requestTitle,
  titleRefreshExcerpt,
} from "../utils/chat-title";

export type ConversationExportFormat =
  | "raw-jsonl"
  | "messages-jsonl"
  | "csv"
  | "sharegpt-jsonl"
  | typeof CONVERSATION_MARKDOWN_FORMAT
  | typeof CONVERSATION_HTML_FORMAT
  | typeof CONVERSATION_PDF_FORMAT;

/** Built on call: an import cycle makes module-load label reads throw. */
export function chatExportOptions(): Array<{
  label: string;
  format: ConversationExportFormat;
}> {
  return [
    { label: "Training JSONL", format: "raw-jsonl" },
    { label: "Message JSONL", format: "messages-jsonl" },
    { label: "CSV", format: "csv" },
    { label: "ShareGPT JSONL", format: "sharegpt-jsonl" },
    { label: CONVERSATION_MARKDOWN_LABEL, format: CONVERSATION_MARKDOWN_FORMAT },
    { label: CONVERSATION_HTML_LABEL, format: CONVERSATION_HTML_FORMAT },
    { label: CONVERSATION_PDF_LABEL, format: CONVERSATION_PDF_FORMAT },
  ];
}

export async function exportConversationByFormat(
  threadId: string,
  format: ConversationExportFormat,
): Promise<void> {
  const liveBranch = liveThreadBranch(threadId);
  const {
    exportConversationCsv,
    exportConversationHtml,
    exportConversationMarkdown,
    exportConversationPdf,
    exportConversationMessagesJsonl,
    exportConversationRawJsonl,
    exportConversationShareGPT,
  } = await import("../prompt-storage/prompt-storage-dialog");
  switch (format) {
    case "raw-jsonl":
      return exportConversationRawJsonl(threadId, liveBranch);
    case "messages-jsonl":
      return exportConversationMessagesJsonl(threadId, liveBranch);
    case "csv":
      return exportConversationCsv(threadId, liveBranch);
    case "sharegpt-jsonl":
      return exportConversationShareGPT(threadId, liveBranch);
    case CONVERSATION_MARKDOWN_FORMAT:
      return exportConversationMarkdown(threadId, liveBranch);
    case CONVERSATION_HTML_FORMAT:
      return exportConversationHtml(threadId, liveBranch);
    case CONVERSATION_PDF_FORMAT:
      return exportConversationPdf(threadId, liveBranch);
    default: {
      const unhandled: never = format;
      throw new Error(`Unhandled export format: ${String(unhandled)}`);
    }
  }
}

export function getSidebarItemThreadIds(item: SidebarItem): string[] {
  return item.threadIds?.length ? item.threadIds : [item.id];
}

export function canForkChatRow(item: SidebarItem): boolean {
  return item.type === "single";
}

/** Settle settings and live pages first, or the fork's copy loses a debounced edit. */
export async function forkChatRow(item: SidebarItem) {
  const messageId = liveThreadBranch(item.id)?.at(-1);
  await livePages.settle(item.id);
  await settleThreadScopedSettingsForCopy(item.id);
  try {
    return await forkChatThread(item.id, {
      messageId,
      newThreadId: crypto.randomUUID(),
      createdAt: Date.now(),
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "";
    if (message.includes("still generating")) throw forkRefused();
    throw error;
  }
}

function forkRefused(): Error {
  return Object.assign(
    new Error("This chat is still generating. Fork it once it finishes."),
    { unslothForkRefused: true },
  );
}

export type RegenerateTitleOutcome =
  | "renamed"
  | "unchanged"
  | "empty"
  | "busy"
  | "failed";

const regeneratingTitles = new Set<string>();
const TITLE_MODEL_WAIT_MS = 25_000;
const TITLE_STATUS_WAIT_MS = 5_000;
const TITLE_REGENERATE_DEADLINE_MS = 30_000;

async function titleFromModel(checkpoint: string, excerpt: string): Promise<string | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TITLE_MODEL_WAIT_MS);
  const timedOut = new Promise<never>((_, reject) => {
    controller.signal.addEventListener("abort", () => reject(new Error("title request timed out")), { once: true });
  });
  timedOut.catch(() => undefined);
  try {
    const request = await Promise.race([buildTitleRefreshRequest(checkpoint, excerpt), timedOut]);
    if (!request) return null;
    return await Promise.race([
      requestTitle(request, (attempt) => streamChatCompletions(attempt, controller.signal)),
      timedOut,
    ]);
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/** Naming an idle-unloaded local model would make the backend reload it. */
async function titleModelServing(checkpoint: string): Promise<boolean> {
  if (parseExternalModelId(checkpoint) !== null) return !isClaudeAgentCheckpoint(checkpoint);
  const wait = disposableTimeoutSignal(TITLE_STATUS_WAIT_MS);
  try {
    // Raced too: the 401 token refresh ignores the signal.
    const timedOut = new Promise<never>((_, reject) => {
      wait.signal.addEventListener("abort", () => reject(new Error("status check timed out")), { once: true });
    });
    timedOut.catch(() => undefined);
    const status = await Promise.race([getInferenceStatus(wait.signal, checkpoint), timedOut]);
    if (!status.active_model || status.is_audio || status.is_diffusion) return false;
    const want = normalizeModelIdentity(checkpoint);
    return [status.model_identifier, status.active_model, ...(status.serving_checkpoints ?? [])].some(
      (id) => !!id && (id === checkpoint || normalizeModelIdentity(id) === want),
    );
  } catch {
    return false;
  } finally {
    wait.dispose();
  }
}

export async function regenerateChatTitle(
  item: SidebarItem,
): Promise<RegenerateTitleOutcome> {
  if (regeneratingTitles.has(item.id)) return "busy";
  regeneratingTitles.add(item.id);
  // An expired run must not write: a retry may own the chat.
  const run = { expired: false };
  let timer: ReturnType<typeof setTimeout> | undefined;
  const deadline = new Promise<RegenerateTitleOutcome>((resolve) => {
    timer = setTimeout(() => {
      run.expired = true;
      resolve("failed");
    }, TITLE_REGENERATE_DEADLINE_MS);
  });
  try {
    return await Promise.race([regenerateChatTitleNow(item, run), deadline]);
  } finally {
    clearTimeout(timer);
    regeneratingTitles.delete(item.id);
  }
}

export async function regenerateChatTitleWithToast(chat: SidebarItem): Promise<void> {
  const toastId = `regenerate-title-${chat.id}`;
  const slow = setTimeout(() => toast.loading("Regenerating title...", { id: toastId }), 400);
  const outcome = await regenerateChatTitle(chat);
  clearTimeout(slow);
  if (outcome === "busy") return;
  if (outcome === "empty") {
    toast.error("This chat has no messages to title yet.", { id: toastId });
  } else if (outcome === "failed") {
    toast.error("Could not regenerate the title.", { id: toastId });
  } else {
    toast.dismiss(toastId);
  }
}

async function withTitledLiveBlocks(messages: MessageRecord[]): Promise<MessageRecord[]> {
  const texts = messages.flatMap(({ content }) =>
    Array.isArray(content) ? content.map((part) => (part.type === "text" ? part.text : "")) : String(content ?? ""),
  );
  if (!texts.some(mayHoldLive)) return messages;
  const [{ messagesWithLiveTitles }, { liveNames }] = await Promise.all([
    import("../live/live-text"),
    import("../live/live-names"),
  ]);
  return messagesWithLiveTitles(messages, liveNames());
}

async function regenerateChatTitleNow(
  item: SidebarItem,
  run: { expired: boolean },
): Promise<RegenerateTitleOutcome> {
  try {
    const threadId = getSidebarItemThreadIds(item)[0];
    const liveBranch = liveThreadBranch(threadId);
    const { params, modelLoading } = useChatRuntimeStore.getState();
    const selected = !modelLoading ? params.checkpoint : "";
    const [thread, raw, panes] = await Promise.all([
      getStoredChatThread(threadId),
      listStoredChatMessages(threadId).then(withTitledLiveBlocks),
      item.type === "single"
        ? Promise.resolve(null)
        : listStoredChatThreads({ pairId: item.id, includeArchived: true }),
    ]);
    const storedIds = new Set(raw.map((m) => m.id));
    const headId = liveBranch?.length
      ? ([...liveBranch].reverse().find((id) => storedIds.has(id)) ?? null)
      : savedBranchHead(threadId, raw);
    const branch = raw.some((m) => m.parentId != null)
      ? orderByParentChain(raw, { includeSiblings: false, headId })
      : raw;
    if (!titleRefreshExcerpt(branch)) return "empty";
    const startTitle = thread?.title;
    let serving: { checkpoint: string; excerpt: string } | undefined;
    for (const { checkpoint, turns } of refreshTitleSources(branch, selected)) {
      const excerpt = titleRefreshExcerpt(turns);
      if (!excerpt || !(await titleModelServing(checkpoint))) continue;
      serving = { checkpoint, excerpt };
      break;
    }
    const title = serving
      ? await titleFromModel(serving.checkpoint, serving.excerpt)
      : heuristicChatTitle(branch);
    if (!title) return serving ? "failed" : "empty";
    if (panes ? panes.every((pane) => pane.title === title) : title === startTitle) return "unchanged";
    if (run.expired) return "failed";
    const targets = panes
      ? [...new Map(panes.map((pane) => [pane.id, pane.title])).entries()]
      : [[threadId, startTitle] as const];
    try {
      await Promise.all(
        targets.map(([id, before]) =>
          updateChatThread(id, { title }, { expectedTitle: before, preserveTitleModifiedAt: true }),
        ),
      );
    } catch {
      return (await getStoredChatThread(threadId))?.title !== startTitle ? "unchanged" : "failed";
    }
    return "renamed";
  } catch {
    return "failed";
  }
}

/** The sandbox sessions this chat's stored tool results name. */
export async function recordedSandboxSessionIds(
  ids: string[],
): Promise<string[]> {
  const recorded: string[] = [];
  // app-sidebar's export contract forbids a concurrent await here.
  for (const threadId of ids) {
    recorded.push(
      ...allRecordedSandboxSessionIds(await listStoredChatMessages(threadId)),
    );
  }
  return [...new Set(recorded)];
}

export async function sandboxSessionIdsHolding(
  ids: string[],
): Promise<string[]> {
  const recorded = await recordedSandboxSessionIds(ids);
  // A shared project sandbox is no evidence this chat wrote there.
  const held: string[] = [];
  for (const candidate of ids) {
    if (recorded.includes(candidate)) continue;
    if (await sandboxHasFiles(candidate)) held.push(candidate);
  }
  return [...new Set([...recorded, ...held])];
}
