// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { authFetch } from "@/features/auth";
import {
  SANDBOX_FILE_TOOLS,
  folderSession,
  isLaterVersion,
  isSandboxToolResult,
  sandboxFilePath,
  sideSession,
} from "@/components/assistant-ui/sandbox-files";

import {
  createHaystackCache,
  haystackHasTerms,
  matchesSearch,
  searchTerms,
} from "@/lib/search-match";
import { cn } from "@/lib/utils";
import { translate } from "@/i18n";
import { BookmarkIcon, TrashIcon } from "@/lib/hugeicons-derived";
import {
  Download01Icon,
  LeftToRightListBulletIcon,
  Search01Icon,
  Cancel01Icon,
  Edit03Icon,
  PlusSignIcon,
  UndoIcon,
  Upload01Icon,
  ViewIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { PlayIcon } from "@/lib/play-icon";
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { SortablePromptItems } from "./sortable-prompt-items";
import {
  acquire,
  lockKey,
  release,
  sameListDraft,
  samePromptDraft,
} from "./mutation-lock";
import { Tick02Icon } from "@/lib/tick-icon";
import {
  type ReactElement,
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";
import {
  type PromptEntry,
  type PromptKind,
  type PromptListEntry,
  bulkSavePromptEntries,
  bulkSavePromptLists,
  deletePromptEntry,
  deletePromptList,
  listPromptEntries,
  listPromptLists,
  savePromptEntry,
  savePromptList,
} from "../api/prompts-api";
import {
  getStoredChatThread,
  listStoredChatMessages,
  listStoredChatThreads,
  saveStoredChatThread,
  syncStoredChatMessages,
} from "../utils/chat-history-storage";
import { listChatProjects, notifyChatHistoryUpdated } from "../api/chat-api";
import { zipEntryPaths } from "../utils/export-file-names";
import { zipFiles } from "../utils/zip-files";
import { resolveChatInstructions, toolResultModelText } from "../api/chat-adapter";
import { toolCallReplayArguments } from "../tool-call-arguments";
import { codexLocalToolRoundId, startsNewCodexToolRound } from "../codex-reasoning";
import { replyModel } from "../model-switch";
import { threadScopedDefault } from "../stores/chat-runtime-store";
import { settleThreadScopedSettingsForCopy } from "../stores/compare-settings-store";
import { usePlusMenuPrefsStore } from "../stores/plus-menu-prefs-store";
import type { ThreadRecord, MessageRecord } from "../types";
// eslint-disable-next-line no-restricted-imports -- The characters barrel reaches back into @/features/chat (an import cycle).
import { characterChatTranscript } from "@/features/characters/export-transcript";
import {
  buildNamedConversationsMarkdown,
  conversationExportBasename,
  conversationModelLabel,
  createConversationMarkdownBuilder,
  createConversationMarkdownExporter,
} from "../utils/conversation-markdown-export";
import { COMBINED_CSV_HEADER, csvDocument, csvEscape, CSV_MIME, PROMPT_LIST_CSV_HEADER, PROMPT_LISTS_CSV_HEADER, PROMPTS_CSV_HEADER } from "../utils/csv-export";
import { parseCsv } from "../utils/csv-parse";
import {
  canMergeConversationExport,
  conversationJsonlBody,
  exportFormatIncludesSiblings,
  ndjsonBody,
} from "../utils/ndjson";
import { runWithConcurrency } from "../utils/run-with-concurrency";
import { savedBranchHead } from "../utils/branch-head";
import { orderByParentChain } from "../utils/message-order";
import { liveThreadBranch } from "../utils/live-thread-head";
import { unwrapPastedTextContent } from "../utils/pasted-text.ts";
import { trainingToolPart } from "../utils/training-tool-part";
import {
  CONVERSATION_MARKDOWN_MIME_TYPE,
  buildConversationMarkdown,
  contentBlocksToMarkdownBlocks,
  renderConversationBlocks,
} from "../utils/conversation-markdown";
import { numberedSourceMarks, withoutSourceMarks } from "@/components/assistant-ui/citation-refs";
import {
  CONVERSATION_HTML_MIME_TYPE,
  CONVERSATION_PDF_MIME_TYPE,
  type NamedConversationHtml,
  buildConversationHtmlBody,
  buildConversationHtmlDocument,
  hasDrawnFormulas,
  isDataImage,
} from "../utils/conversation-html";
import { renderConversationPdf } from "../api/chat-export-api";
import { planChatItemSources } from "../utils/project-source-plan";
import { withoutProjectPassages } from "../utils/reply-source-markdown";
import { stripSearchImageTokens } from "../search-images/search-images.ts";
import {
  filesOutsideProject,
  saveMarkdownAsProjectSource,
} from "@/features/rag/api/save-markdown-source";

const promptHaystack = createHaystackCache((entry: PromptEntry) => [entry.name, entry.text]);
const listHaystack = createHaystackCache((entry: PromptListEntry) => [entry.name, ...entry.items]);

function newId(): string {
  return crypto.randomUUID().replace(/-/g, "").slice(0, 12);
}

function now(): number {
  return Date.now();
}

function sanitizeFilename(name: string): string {
  return name.replace(/[\\/:*?"<>|]/g, "_").slice(0, 80) || "export";
}

async function downloadBlob(
  content: string | Blob | Uint8Array,
  filename: string,
  mimeType: string,
): Promise<void> {
  await downloadFile(content, filename, mimeType);
}

function exportPromptJsonl(entry: PromptEntry): Promise<void> {
  return downloadBlob(
    ndjsonBody([JSON.stringify({ name: entry.name, text: entry.text })]),
    `${sanitizeFilename(entry.name)}.jsonl`,
    "application/x-ndjson",
  );
}

function exportPromptCsv(entry: PromptEntry): Promise<void> {
  return downloadBlob(
    csvDocument([PROMPTS_CSV_HEADER, `${csvEscape(entry.name)},${csvEscape(entry.text)}`]),
    `${sanitizeFilename(entry.name)}.csv`,
    CSV_MIME,
  );
}

function exportAllPromptsJsonl(entries: PromptEntry[]): Promise<void> {
  const lines = entries.map((e) => JSON.stringify({ name: e.name, text: e.text }));
  return downloadBlob(ndjsonBody(lines), "prompts.jsonl", "application/x-ndjson");
}

function exportAllPromptsCsv(entries: PromptEntry[]): Promise<void> {
  const rows = entries.map((e) => `${csvEscape(e.name)},${csvEscape(e.text)}`).join("\n");
  return downloadBlob(csvDocument([PROMPTS_CSV_HEADER, rows]), "prompts.csv", CSV_MIME);
}

function exportListJsonl(entry: PromptListEntry): Promise<void> {
  return downloadBlob(
    ndjsonBody([JSON.stringify({ name: entry.name, items: entry.items })]),
    `${sanitizeFilename(entry.name)}.jsonl`,
    "application/x-ndjson",
  );
}

function exportAllListsJsonl(entries: PromptListEntry[]): Promise<void> {
  const lines = entries.map((e) => JSON.stringify({ name: e.name, items: e.items }));
  return downloadBlob(ndjsonBody(lines), "prompt-lists.jsonl", "application/x-ndjson");
}

function exportListCsv(entry: PromptListEntry): Promise<void> {
  const rows = entry.items
    .map((text, i) => `${csvEscape(entry.name)},${i + 1},${csvEscape(text)}`)
    .join("\n");
  return downloadBlob(
    csvDocument([PROMPT_LIST_CSV_HEADER, rows]),
    `${sanitizeFilename(entry.name)}.csv`,
    CSV_MIME,
  );
}

function exportAllListsCsv(entries: PromptListEntry[]): Promise<void> {
  const numbered = entries.length > 1;
  const rows = entries
    .flatMap((e, n) =>
      e.items.map((text, i) => `${numbered ? `${n + 1},` : ""}${csvEscape(e.name)},${i + 1},${csvEscape(text)}`),
    )
    .join("\n");
  const header = numbered ? PROMPT_LISTS_CSV_HEADER : PROMPT_LIST_CSV_HEADER;
  return downloadBlob(csvDocument([header, rows]), "prompt-lists.csv", CSV_MIME);
}

type RewriteText = (text: string) => string;

function contentBlocksToText(content: unknown, rewrite: RewriteText = (text) => text): string {
  if (typeof content === "string") return rewrite(content);
  if (!Array.isArray(content)) return JSON.stringify(content);
  const parts: string[] = [];
  for (const part of content) {
    if (!part || typeof part !== "object") continue;
      const p = part as Record<string, unknown>;
      if (p.type === "text" && typeof p.text === "string") {
        parts.push(rewrite(p.text));
      } else if (p.type === "reasoning" || p.type === "thinking") {
        const thinkText =
          typeof p.thinking === "string"
            ? p.thinking
            : typeof p.text === "string"
              ? p.text
              : "";
        if (thinkText) {
          parts.push("[thinking]\n" + rewrite(thinkText) + "\n[/thinking]");
        }
      } else if (p.type === "tool-call") {
        // Export model-visible text so base64 images and card metadata stay out.
        const result = toolResultModelText(
          p.result,
          typeof p.toolName === "string" ? p.toolName : undefined,
        );
        parts.push(
          JSON.stringify({
            tool_call: p.toolName,
            args: p.args,
            result,
          }),
        );
      } else if (p.type === "image") {
        parts.push("[image attachment]");
      } else if (p.type === "audio") {
        parts.push("[audio attachment]");
      }
    }
    return parts.join("\n\n");
  }

async function loadConversationMessages(
  threadId: string,
  options: {
    stored?: StoredChat;
    emptyMessage?: string;
    includeSiblings?: boolean;
    includeInstructions?: boolean;
    liveBranch?: string[] | null;
    /** Training formats: a chat template must see user and assistant turns alternate. */
    alternating?: boolean;
  } = {},
) {
  const {
    emptyMessage = "No messages in this conversation to export.",
    includeSiblings = true,
    includeInstructions = true,
    stored,
    liveBranch = stored ? stored.liveBranch : liveThreadBranch(threadId),
    alternating = false,
  } = options;
  const [raw, instructions] = stored
    ? [stored.raw, stored.instructions]
    : await Promise.all([
        listStoredChatMessages(threadId),
        includeInstructions ? chatInstructionsTurn(threadId) : [],
      ]);
  if (raw.length === 0) {
    toast.info(emptyMessage);
    return null;
  }
  // preserve DB order for legacy flat threads because parent-chain traversal would reverse it
  const hasParentIds = raw.some((m) => (m as { parentId?: unknown }).parentId != null);
  const ordered = hasParentIds
    ? (orderByParentChain(raw, {
        includeSiblings,
        headId: branchHeadId(threadId, liveBranch, raw),
      }) as typeof raw)
    : raw;
  // A character chat never sent the chat's instructions: its prompt was built from the cards.
  return characterChatTranscript(ordered, alternating) ?? [...instructions, ...ordered];
}

type StoredChat = {
  raw: MessageRecord[];
  instructions: MessageRecord[];
  thread: ThreadRecord | undefined;
  liveBranch: string[] | null;
};

async function readStoredChat(threadId: string): Promise<StoredChat> {
  const liveBranch = liveThreadBranch(threadId);
  const [raw, { thread, turn }] = await Promise.all([
    listStoredChatMessages(threadId),
    chatInstructions(threadId),
  ]);
  return { raw, instructions: turn, thread, liveBranch };
}

const CHATS_READ_AHEAD = 5;

/** Each chat is handed out on its turn, so files, toasts and errors keep their order. */
function readAhead(threadIds: string[]): (threadId: string) => Promise<StoredChat> {
  const reads = new Map<string, Promise<StoredChat>>();
  let next = 0;
  return (threadId) => {
    while (next < threadIds.length && reads.size < CHATS_READ_AHEAD) {
      const id = threadIds[next++];
      const read = readStoredChat(id);
      // A failed read counts when its chat is due, not before.
      read.catch(() => undefined);
      reads.set(id, read);
    }
    const read = reads.get(threadId) ?? readStoredChat(threadId);
    reads.delete(threadId);
    return read;
  };
}

async function chatInstructionsTurn(threadId: string): Promise<MessageRecord[]> {
  return (await chatInstructions(threadId)).turn;
}

async function chatInstructions(
  threadId: string,
): Promise<{ thread: ThreadRecord | undefined; turn: MessageRecord[] }> {
  // pending instruction edits are absent from storage even though the next reply already uses them
  await settleThreadScopedSettingsForCopy(threadId);
  const thread = await getStoredChatThread(threadId);
  if (!thread) return { thread, turn: [] };
  const text = await resolveChatInstructions(
    threadId,
    thread.settings?.systemPrompt ?? threadScopedDefault("systemPrompt"),
    thread.settings?.systemVariables ?? threadScopedDefault("systemVariables"),
    async () => thread,
  );
  if (!text) return { thread, turn: [] };
  return {
    thread,
    turn: [
      {
        id: `${threadId}-instructions`,
        threadId,
        role: "system",
        content: [{ type: "text", text }],
        createdAt: thread.createdAt,
      },
    ],
  };
}

// use the visible stored turn because a generating reply is absent and the newest leaf may replace it
function branchHeadId(
  threadId: string,
  liveBranch: string[] | null,
  raw: Array<{ id: string }>,
): string | null | undefined {
  // An empty live branch means history has not refilled after a chat switch.
  if (!liveBranch?.length) return savedBranchHead(threadId, raw);
  const storedIds = new Set(raw.map((m) => m.id));
  return [...liveBranch].reverse().find((id) => storedIds.has(id)) ?? null;
}

function exportTs(): string {
  return new Date().toISOString().slice(0, 19).replace(/:/g, "-");
}

async function conversationBasename(threadId: string): Promise<string> {
  // Best effort: the content is already loaded, so a failed name lookup must not fail the export.
  const thread = await getStoredChatThread(threadId).catch(() => undefined);
  return conversationExportBasename(thread, new Date());
}

// attachment content is separate from message content and must be flattened for export
function messageToText(
  msg: { role?: unknown; content: unknown; attachments?: unknown },
  rewriteReply?: RewriteText,
): string {
  const parts: string[] = [];
  const main = contentBlocksToText(msg.content, msg.role === "assistant" ? rewriteReply : undefined);
  if (main) parts.push(main);
  if (Array.isArray(msg.attachments)) {
    for (const attachment of msg.attachments as Array<{ content?: unknown }>) {
      if (!attachment?.content) continue;
      const attText = unwrapPastedTextContent(
        contentBlocksToText(attachment.content),
      );
      if (attText) parts.push(attText);
    }
  }
  return parts.join("\n\n");
}

function messageToMarkdown(
  msg: { role?: unknown; content: unknown; attachments?: unknown },
  format: "markdown" | "html" | "pdf" = "markdown",
): string {
  const normalizeToolResult = toolResultModelText;
  const blocks = contentBlocksToMarkdownBlocks(msg.content, normalizeToolResult, msg.role);
  if (Array.isArray(msg.attachments)) {
    for (const attachment of msg.attachments as Array<{ content?: unknown }>) {
      if (!attachment?.content) continue;
      blocks.push(
        ...contentBlocksToMarkdownBlocks(
          attachment.content,
          normalizeToolResult,
        ).map((block) =>
          block.kind === "text"
            ? { ...block, text: unwrapPastedTextContent(block.text) }
            : block,
        ),
      );
    }
  }
  return renderConversationBlocks(blocks, format);
}

// OpenAI messages format: tool_calls + role tool, images as image_url, audio dropped.

type OAIContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } };

type OAIToolCall = {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
};

type OAIMessage =
  | { role: "user" | "system"; content: string | OAIContentPart[] }
  | { role: "assistant"; content: string | null; reasoning_content?: string; tool_calls?: OAIToolCall[] }
  | { role: "tool"; tool_call_id: string; name: string; content: string };

function messageToOpenAI(
  msg: { role: unknown; content: unknown; attachments?: unknown },
  { reasoningField = false }: { reasoningField?: boolean } = {},
): OAIMessage[] {
  const role = (msg.role as string) ?? "user";
  const blocks = Array.isArray(msg.content) ? msg.content : [];
  const attachments = Array.isArray(msg.attachments) ? msg.attachments : [];

  const allParts: Record<string, unknown>[] = [
    ...blocks.map((b) => b as Record<string, unknown>),
    ...attachments.flatMap((a) => {
      const att = a as { content?: unknown };
      if (!Array.isArray(att.content)) return [];
      return (att.content as Record<string, unknown>[]).map((part) =>
        part?.type === "text" && typeof part.text === "string"
          ? { ...part, text: unwrapPastedTextContent(part.text) }
          : part,
      );
    }),
  ];

  if (role === "assistant") {
    const out: OAIMessage[] = [];
    let textParts: string[] = [];
    let reasoning: string[] = [];
    let toolCalls: OAIToolCall[] = [];
    let toolResults: OAIMessage[] = [];
    let callCount = 0;
    let roundId: number | null = null;

    const flush = () => {
      const content = textParts.join("\n\n") || null;
      const thought = reasoning.length > 0 ? { reasoning_content: reasoning.join("\n\n") } : {};
      out.push(
        toolCalls.length > 0
          ? { role: "assistant", content, ...thought, tool_calls: toolCalls }
          : { role: "assistant", content: content ?? "", ...thought },
        ...toolResults,
      );
      textParts = [];
      reasoning = [];
      toolCalls = [];
      toolResults = [];
      roundId = null;
    };
    const pushText = (text: string) => {
      if (!text.trim()) return;
      // A call with no result stays with its text, or tool_calls would be unanswered.
      if (toolResults.length > 0) flush();
      textParts.push(text);
    };

    for (const p of allParts) {
      if (p.type === "text" && typeof p.text === "string") {
        pushText(p.text);
      } else if (p.type === "reasoning" || p.type === "thinking") {
        const t = typeof p.thinking === "string" ? p.thinking : typeof p.text === "string" ? p.text : "";
        if (!reasoningField) {
          if (t) pushText(`<thinking>\n${t}\n</thinking>`);
        } else if (t.trim()) {
          // Reasoning after a tool result belongs to the next turn.
          if (toolResults.length > 0) flush();
          reasoning.push(t);
        }
      } else if (p.type === "image" && typeof p.image === "string" && p.image) {
        if (!reasoningField) pushText("[image attachment]");
      } else if (p.type === "tool-call") {
        const callRoundId = codexLocalToolRoundId(p.provenance);
        // A completed local call with no round (a forced recall) is its own exchange, as in the chat adapter.
        // Training takes every call with no round so: batched, the second would not see the first's result.
        const ownPair =
          callRoundId === null &&
          (reasoningField ||
            (p.provenance as { source?: unknown } | undefined)?.source === "local") &&
          p.result !== undefined &&
          p.result !== null;
        if (toolCalls.length > 0 && (ownPair || startsNewCodexToolRound(roundId, callRoundId))) flush();
        if (callRoundId !== null) roundId = callRoundId;
        const id = typeof p.toolCallId === "string" ? p.toolCallId : `call_${callCount}`;
        callCount++;
        const name = typeof p.toolName === "string" ? p.toolName : "unknown";
        const argsStr = toolCallReplayArguments(
          typeof p.argsText === "string" ? p.argsText : undefined,
          p.args,
        );
        toolCalls.push({ id, type: "function", function: { name, arguments: argsStr } });
        if (p.result !== undefined && p.result !== null) {
          const modelText = toolResultModelText(p.result, name);
          const resultStr =
            typeof modelText === "string" ? modelText : JSON.stringify(modelText);
          toolResults.push({ role: "tool", tool_call_id: id, name, content: resultStr });
          if (ownPair) flush();
        }
      }
    }

    if (out.length === 0 || textParts.length > 0 || reasoning.length > 0 || toolCalls.length > 0) flush();
    return out;
  }

  const contentParts: OAIContentPart[] = [];
  let hasNonText = false;

  for (const p of allParts) {
    if (p.type === "text" && typeof p.text === "string") {
      contentParts.push({ type: "text", text: p.text });
    } else if (p.type === "image" && typeof p.image === "string") {
      contentParts.push({ type: "image_url", image_url: { url: p.image } });
      hasNonText = true;
    }
  }

  if (!hasNonText) {
    const text = contentParts.map((p) => (p.type === "text" ? p.text : "")).join("\n\n");
    return text ? [{ role: role as "user" | "system", content: text }] : [];
  }
  return contentParts.length > 0 ? [{ role: role as "user" | "system", content: contentParts }] : [];
}

// ShareGPT training JSONL (human/system/gpt turns).
export async function exportConversationShareGPT(
  threadId: string,
  liveBranch?: string[] | null,
): Promise<void> {
  return exportConversation(threadId, "sharegpt", liveBranch);
}

// OpenAI/ChatML JSONL: {"messages": [{"role","content"}, ...]} per conversation; Unsloth reads this as a ChatML dataset.
export async function exportConversationRawJsonl(
  threadId: string,
  liveBranch?: string[] | null,
): Promise<void> {
  return exportConversation(threadId, "jsonl-raw", liveBranch);
}

export async function exportConversationMessagesJsonl(
  threadId: string,
  liveBranch?: string[] | null,
): Promise<void> {
  return exportConversation(threadId, "jsonl-messages", liveBranch);
}

export async function exportConversationCsv(
  threadId: string,
  liveBranch?: string[] | null,
): Promise<void> {
  return exportConversation(threadId, "csv", liveBranch);
}

const loadDisplayedBranchMessages = (
  threadId: string,
  options: {
    emptyMessage?: string;
    includeInstructions?: boolean;
    liveBranch?: string[] | null;
    stored?: StoredChat;
  } = {},
) => loadConversationMessages(threadId, { ...options, includeSiblings: false });

export const buildConversationMarkdownForThread =
  createConversationMarkdownBuilder({
    loadMessages: loadDisplayedBranchMessages,
    renderMessage: messageToMarkdown,
  });

const storedChatMarkdown = (threadId: string, stored?: StoredChat): Promise<string | null> =>
  createConversationMarkdownBuilder<MessageRecord>({
    loadMessages: (id) => loadDisplayedBranchMessages(id, { stored }),
    renderMessage: messageToMarkdown,
  })(threadId);

export const exportConversationMarkdown = (
  threadId: string,
  liveBranch?: string[] | null,
): Promise<void> => createConversationMarkdownExporter<MessageRecord>({
  loadMessages: (id) => loadDisplayedBranchMessages(id, { liveBranch }),
  renderMessage: messageToMarkdown,
  download: downloadBlob,
  exportBasename: conversationBasename,
  notifyNoContent: () => toast.info("No exportable content."),
})(threadId);

async function loadConversationForHtml(
  threadId: string,
  format: "html" | "pdf",
  title?: string,
  liveBranch?: string[] | null,
  stored?: StoredChat,
): Promise<NamedConversationHtml | null> {
  const messages = await loadDisplayedBranchMessages(threadId, { liveBranch, stored });
  if (!messages) return null;
  const thread = stored
    ? stored.thread
    : await getStoredChatThread(threadId).catch(() => undefined);
  const side = thread?.pairId ? threadId : undefined;
  const converted = await Promise.all(messages.map(async (msg) => {
      const images: string[] = [];
      const rest = {
        content: takeDataImages(await withSandboxImages(msg.content, side), images),
        attachments: msg.attachments?.map((attachment) => ({
          content: takeDataImages(attachment?.content, images),
        })),
      };
      // Stored records hold what the live message keeps under metadata.custom.
      const model =
        msg.role === "assistant"
          ? replyModel({ ...msg, metadata: { custom: msg.metadata } })
          : undefined;
      return {
        role: String(msg.role ?? ""),
        content: stripSearchImageTokens(
          msg.role === "user" || msg.role === "system"
            ? messageToText(rest)
            : messageToMarkdown({ ...rest, role: msg.role }, format),
        ),
        images,
        model: model?.name,
        quant: model?.quant,
      };
    }));
  // The chat's model is only its latest; once replies name their own, it would mislabel earlier ones.
  const repliesNamed = converted.some(
    (msg) => msg.model && (msg.content.trim() || msg.images.length > 0),
  );
  return {
    title: title ?? (thread?.title?.trim() || "Conversation"),
    model:
      format === "pdf" && !repliesNamed
        ? conversationModelLabel(thread?.modelId) || undefined
        : undefined,
    messages: converted,
  };
}

async function withSandboxImages(content: unknown, side?: string): Promise<unknown> {
  if (!Array.isArray(content)) return content;
  const parts = await Promise.all(
    content.map(async (part) => {
      const { type, toolName, result } = (part ?? {}) as Record<string, unknown>;
      if (
        type !== "tool-call" ||
        typeof toolName !== "string" ||
        !SANDBOX_FILE_TOOLS.has(toolName) ||
        !isSandboxToolResult(result)
      ) {
        return [part];
      }
      const { images } = result as typeof result & { images: unknown[] };
      const session = side ? sideSession(folderSession(result), side) : folderSession(result);
      const pictures = await Promise.all(
        images
          .filter((name): name is string => typeof name === "string" && name.length > 0)
          .map((name) => sandboxImageMarkdown(session, name)),
      );
      return [part, ...pictures.map((text) => ({ type: "text", text }))];
    }),
  );
  return parts.flat();
}

// marked overflows V8's fixed regexp backtrack stack on a data URL of about 8M characters.
const MAX_INLINE_IMAGE_BYTES = 4 * 1024 * 1024;

async function sandboxImageMarkdown(sessionId: string, name: string): Promise<string> {
  const alt = name.replace(/[\\[\]]/g, "\\$&");
  const textBlock = (label: string) => renderConversationBlocks([{ kind: "attachment", label }], "html");
  const response = await authFetch(sandboxFilePath(sessionId, name)).catch(() => null);
  const blob = response?.ok ? await response.blob().catch(() => null) : null;
  const src = blob && blob.size <= MAX_INLINE_IMAGE_BYTES ? await blobDataUrl(blob) : "";
  if (!isDataImage(src)) return textBlock(`[image: ${name}]`);
  const picture = `![${alt}](${src})`;
  return response && isLaterVersion(response)
    ? `${picture}\n\n${textBlock(translate("linkMenu.versionNotKept", { name }))}`
    : picture;
}

function blobDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.onerror = () => resolve("");
    reader.readAsDataURL(blob);
  });
}

function takeDataImages(content: unknown, images: string[]): unknown {
  if (!Array.isArray(content)) return content;
  return content.filter((part) => {
    const { type, image } = (part ?? {}) as { type?: unknown; image?: unknown };
    if (type !== "image" || typeof image !== "string" || !isDataImage(image)) {
      return true;
    }
    images.push(image);
    return false;
  });
}

async function htmlDocument(title: string, body: string): Promise<string> {
  if (!hasDrawnFormulas(body)) return buildConversationHtmlDocument(title, body);
  const { formulaCss } = await import("../utils/formula-css");
  return buildConversationHtmlDocument(title, body, await formulaCss(body));
}

async function pdfBytes(title: string, body: string, model?: string): Promise<Uint8Array> {
  const pending = toast.loading("Rendering PDF...");
  try {
    if (body.includes('<code class="language-')) {
      const { highlightPdfCode } = await import("../utils/pdf-code");
      body = await highlightPdfCode(body);
    }
    return await renderConversationPdf(title, body, model);
  } finally {
    toast.dismiss(pending);
  }
}

async function exportConversationDocument(
  threadId: string,
  format: "html" | "pdf",
  liveBranch?: string[] | null,
): Promise<void> {
  const conversation = await loadConversationForHtml(threadId, format, undefined, liveBranch);
  if (!conversation) return;
  const body = buildConversationHtmlBody([conversation], format === "html");
  if (!body) { toast.info("No exportable content."); return; }
  const basename = await conversationBasename(threadId);
  if (format === "html") {
    await downloadBlob(
      await htmlDocument(conversation.title, body),
      `${basename}.html`,
      CONVERSATION_HTML_MIME_TYPE,
    );
    return;
  }
  await downloadBlob(
    await pdfBytes(conversation.title, body, conversation.model),
    `${basename}.pdf`,
    CONVERSATION_PDF_MIME_TYPE,
  );
}

export const exportConversationHtml = (
  threadId: string,
  liveBranch?: string[] | null,
): Promise<void> => exportConversationDocument(threadId, "html", liveBranch);

export const exportConversationPdf = (
  threadId: string,
  liveBranch?: string[] | null,
): Promise<void> => exportConversationDocument(threadId, "pdf", liveBranch);

// "skipped" must not stop a pair; "failed" already toasted, so stop.
type SaveSourceOutcome = "saved" | "skipped" | "failed";

async function saveConversationAsProjectSource(
  threadId: string,
  projectId: string,
  title: string,
): Promise<SaveSourceOutcome> {
  const messages = await loadDisplayedBranchMessages(threadId, {
    emptyMessage: "No messages in this conversation to save.",
    includeInstructions: false,
  });
  if (!messages) return "skipped";
  const outsideProject = await filesOutsideProject(projectId, messages);
  const markdown = buildConversationMarkdown(
    messages.map((msg) => ({
      role: String(msg.role ?? ""),
      content: stripSearchImageTokens(
        messageToMarkdown({
          ...msg,
          content: withoutProjectPassages(msg.content, outsideProject),
        }),
      ),
    })),
  );
  if (!markdown) {
    toast.info("No content to save.");
    return "skipped";
  }
  const saved = await saveMarkdownAsProjectSource(projectId, markdown, title, {
    quiet: true,
  });
  return saved ? "saved" : "failed";
}

export async function saveChatItemAsProjectSource(
  item: { id: string; title: string; type: string },
  projectId: string,
): Promise<void> {
  const plans = planChatItemSources(
    item,
    item.type === "single" ? [] : await listStoredChatThreads({ pairId: item.id }),
  );
  let saved = 0;
  for (const plan of plans) {
    const outcome = await saveConversationAsProjectSource(
      plan.id,
      projectId,
      plan.title,
    );
    if (outcome === "failed") break;
    if (outcome === "saved") saved += 1;
  }
  if (saved === 1) toast.success("Saved to project sources.");
  else if (saved > 1) {
    toast.success(`Saved ${saved} chats to project sources.`);
  }
}

/** A sidebar row as one markdown document. Compare halves are named by model, since their order is not stable. */
export async function buildChatItemMarkdown(
  item: { id: string; title: string; type: string },
  liveBranch?: string[] | null,
): Promise<string> {
  const plans = planChatItemSources(
    item,
    item.type === "single" ? [] : await listStoredChatThreads({ pairId: item.id }),
  );
  return buildNamedConversationsMarkdown(
    plans,
    liveBranch === undefined
      ? buildConversationMarkdownForThread
      : createConversationMarkdownBuilder<MessageRecord>({
          loadMessages: (id) => loadDisplayedBranchMessages(id, { liveBranch }),
          renderMessage: messageToMarkdown,
        }),
  );
}

export type ConvExportFormat =
  | "jsonl-raw"
  | "jsonl-messages"
  | "csv"
  | "sharegpt"
  | "markdown"
  | "html"
  | "pdf";

const EXPORT_FORMAT_LABELS: Record<ConvExportFormat, string> = {
  "jsonl-raw": "Training JSONL",
  "jsonl-messages": "Message JSONL",
  csv: "CSV",
  sharegpt: "ShareGPT JSONL",
  markdown: "Markdown",
  html: "HTML",
  pdf: "PDF",
};

export const EXPORT_FORMATS_LIST = (
  Object.keys(EXPORT_FORMAT_LABELS) as ConvExportFormat[]
).map((fmt) => ({ fmt, label: EXPORT_FORMAT_LABELS[fmt] }));

export const COMBINED_EXPORT_FORMATS_LIST = EXPORT_FORMATS_LIST.filter(
  ({ fmt }) => canMergeConversationExport(fmt),
);

async function buildThreadContent(
  threadId: string,
  format: ConvExportFormat,
  stored?: StoredChat,
): Promise<string | null> {
  if (format === "markdown") return storedChatMarkdown(threadId, stored);
  const messages = await loadMessagesForFormat(threadId, format, { stored });
  return messages && messagesAsFormat(messages, format);
}

const loadMessagesForFormat = (
  threadId: string,
  format: ConvExportFormat,
  from: { stored?: StoredChat; liveBranch?: string[] | null },
) =>
  loadConversationMessages(threadId, {
    ...from,
    includeSiblings: exportFormatIncludesSiblings(format),
    alternating: format !== "csv",
  });

function messagesAsFormat(
  messages: MessageRecord[],
  format: ConvExportFormat,
): string | null {
  if (format === "jsonl-raw" || format === "jsonl-messages") {
    const oaiMsgs: OAIMessage[] = messages.flatMap((msg) => messageToOpenAI(msg));
    if (oaiMsgs.length === 0) return null;
    return conversationJsonlBody(
      oaiMsgs,
      format === "jsonl-messages" ? "messages" : "training",
    );
  }

  if (format === "sharegpt") {
    const conversations: Array<{ from: string; value: string }> = [];
    for (const msg of messages) {
      const role = msg.role as string;
      const value = messageToText(msg, withoutSourceMarks);
      if (value.trim()) conversations.push({ from: role === "user" ? "human" : role === "system" ? "system" : "gpt", value });
    }
    if (conversations.length === 0) return null;
    return JSON.stringify({ conversations });
  }

  const rows = csvMessageRows(messages);
  return rows.length > 0 ? rows.join("\n") : null;
}

async function exportConversation(
  threadId: string,
  format: ConvExportFormat,
  liveBranch?: string[] | null,
): Promise<void> {
  const messages = await loadMessagesForFormat(threadId, format, { liveBranch });
  if (!messages) return;
  const content = messagesAsFormat(messages, format);
  if (!content) { toast.info("No exportable content."); return; }
  const header = csvHeader(format);
  await downloadBlob(
    header ? csvDocument([header, content]) : ndjsonBody([content]),
    `${await conversationBasename(threadId)}${format === "jsonl-messages" ? " messages" : ""}.${exportExt(format)}`,
    exportMime(format),
  );
}

function csvMessageRows(messages: MessageRecord[]): string[] {
  const rows: string[] = [];
  for (const msg of messages) {
    const content = messageToText(msg, numberedSourceMarks);
    if (!content.trim()) continue;
    rows.push(`${csvEscape(msg.role as string)},${csvEscape(content)}`);
  }
  return rows;
}

async function combinedConversationsCsv(
  threadIds: string[],
  known?: ThreadRecord[],
): Promise<string | null> {
  const rows: string[] = [];
  let chat = 0;
  const conversations = await titledConversations(threadIds, known);
  const read = readAhead(threadIds);
  for (const { id, title } of conversations) {
    const messages = await loadConversationMessages(id, {
      includeSiblings: exportFormatIncludesSiblings("csv"),
      stored: await read(id),
    });
    const messageRows = messages ? csvMessageRows(messages) : [];
    if (messageRows.length === 0) continue;
    chat++;
    const lead = `${chat},${csvEscape(title)},`;
    for (const row of messageRows) rows.push(lead + row);
  }
  return rows.length > 0 ? csvDocument([COMBINED_CSV_HEADER, ...rows]) : null;
}

function csvHeader(format: ConvExportFormat): string {
  return format === "csv" ? "role,content" : "";
}

function exportExt(format: ConvExportFormat): string {
  if (format === "csv") return "csv";
  if (format === "markdown") return "md";
  if (format === "html" || format === "pdf") return format;
  return "jsonl";
}

function exportMime(format: ConvExportFormat): string {
  if (format === "csv") return CSV_MIME;
  if (format === "markdown") return CONVERSATION_MARKDOWN_MIME_TYPE;
  if (format === "html") return CONVERSATION_HTML_MIME_TYPE;
  if (format === "pdf") return CONVERSATION_PDF_MIME_TYPE;
  return "application/x-ndjson";
}

export async function exportBulkConversationsMerged(
  threadIds: string[],
  format: ConvExportFormat,
  basename: string,
  known?: ThreadRecord[],
): Promise<void> {
  if (threadIds.length === 0) { toast.info("No conversations to export."); return; }
  if (!canMergeConversationExport(format) && threadIds.length > 1) {
    toast.info("Message JSONL is available per chat.");
    return;
  }

  if (format === "html" || format === "pdf") {
    const conversations: NamedConversationHtml[] = [];
    const titled = await titledConversations(threadIds, known);
    const read = readAhead(threadIds);
    for (const { id, title } of titled) {
      const conversation = await loadConversationForHtml(id, format, title, undefined, await read(id));
      if (conversation) conversations.push(conversation);
    }
    const body = buildConversationHtmlBody(conversations, format === "html");
    if (!body) { toast.info("No exportable content."); return; }
    const title = conversations.length === 1 ? conversations[0].title : basename;
    await downloadBlob(
      format === "html"
        ? await htmlDocument(title, body)
        : await pdfBytes(title, body, conversations.length === 1 ? conversations[0].model : undefined),
      `${basename}.${format}`,
      exportMime(format),
    );
    return;
  }

  if (format === "markdown" && threadIds.length > 1) {
    const conversations = await titledConversations(threadIds, known);
    const read = readAhead(threadIds);
    const body = await buildNamedConversationsMarkdown(conversations, async (id) =>
      storedChatMarkdown(id, await read(id)),
    );
    if (!body) { toast.info("No exportable content."); return; }
    await downloadBlob(
      body,
      `${basename}.md`,
      CONVERSATION_MARKDOWN_MIME_TYPE,
    );
    return;
  }

  if (format === "csv" && threadIds.length > 1) {
    const body = await combinedConversationsCsv(threadIds, known);
    if (!body) { toast.info("No exportable content."); return; }
    await downloadBlob(body, `${basename}.csv`, CSV_MIME);
    return;
  }

  const parts: string[] = [];
  const header = csvHeader(format);
  const read = readAhead(threadIds);

  for (const id of threadIds) {
    const content = await buildThreadContent(id, format, await read(id));
    if (content) parts.push(content);
  }

  if (parts.length === 0) { toast.info("No exportable content."); return; }

  const body = header
    ? csvDocument([header, ...parts])
    : format === "markdown"
      ? parts[0] ?? ""
      : ndjsonBody(parts);

  await downloadBlob(
    body,
    `${basename}.${exportExt(format)}`,
    exportMime(format),
  );
}

/** Thread titles, with compare halves named by model so the two can be told apart. */
async function titledConversations(
  threadIds: string[],
  known: ThreadRecord[] = [],
): Promise<Array<{ id: string; title: string; projectId: string | null }>> {
  const conversations: Array<{ id: string; title: string; projectId: string | null }> = [];
  const pairs = new Map<string, ThreadRecord[]>();
  const threads = new Map<string, ThreadRecord | undefined>(known.map((t) => [t.id, t]));
  await runWithConcurrency(
    threadIds.filter((id) => !threads.has(id)),
    CHATS_READ_AHEAD,
    async (id) => void threads.set(id, await getStoredChatThread(id)),
  );
  for (const id of threadIds) {
    const thread = threads.get(id);
    conversations.push({
      id,
      title: thread?.title?.trim() || id,
      projectId: thread?.projectId ?? null,
    });
    if (thread?.pairId) {
      const halves = pairs.get(thread.pairId) ?? [];
      halves.push(thread);
      pairs.set(thread.pairId, halves);
    }
  }
  const pairedTitles = new Map<string, string>();
  for (const [pairId, halves] of pairs) {
    if (halves.length < 2) continue;
    const plans = planChatItemSources(
      { id: pairId, title: halves[0].title?.trim() || pairId, type: "pair" },
      halves,
    );
    for (const plan of plans) pairedTitles.set(plan.id, plan.title);
  }
  for (const conversation of conversations) {
    conversation.title = pairedTitles.get(conversation.id) ?? conversation.title;
  }
  return conversations;
}

async function zipPathsByChat(
  threadIds: string[],
  ext: string,
  known?: ThreadRecord[],
): Promise<Map<string, string>> {
  const conversations = await titledConversations(threadIds, known);
  const places = new Set(conversations.map(({ projectId }) => projectId));
  const names = new Map<string, string>();
  if (places.size > 1) {
    for (const project of await listChatProjects({ includeArchived: true }).catch(() => [])) {
      names.set(project.id, project.name);
    }
  }
  return zipEntryPaths(
    conversations.map(({ id, title, projectId }) => ({
      id,
      title,
      folder: places.size > 1 && projectId ? (names.get(projectId) ?? projectId) : null,
    })),
    ext,
  );
}

export async function exportBulkConversationsSeparate(
  threadIds: string[],
  format: ConvExportFormat,
  basename: string,
  known?: ThreadRecord[],
): Promise<void> {
  if (threadIds.length === 0) { toast.info("No conversations to export."); return; }

  const { strToU8 } = await import("fflate");
  const ext = exportExt(format);
  const header = csvHeader(format);
  const files: Record<string, Uint8Array> = {};
  const paths = await zipPathsByChat(threadIds, ext, known);
  const read = readAhead(threadIds);

  for (const id of threadIds) {
    const path = paths.get(id) ?? `${id}.${ext}`;
    const stored = await read(id);
    if (format === "html" || format === "pdf") {
      const conversation = await loadConversationForHtml(id, format, undefined, undefined, stored);
      const body = conversation ? buildConversationHtmlBody([conversation], format === "html") : "";
      if (!conversation || !body) continue;
      files[path] =
        format === "html"
          ? strToU8(await htmlDocument(conversation.title, body))
          : await pdfBytes(conversation.title, body, conversation.model);
      continue;
    }
    const content = await buildThreadContent(id, format, stored);
    if (!content) continue;
    const body = header ? csvDocument([header, content]) : ndjsonBody([content]);
    files[path] = strToU8(body);
  }

  if (Object.keys(files).length === 0) { toast.info("No exportable content."); return; }

  const zipped = await zipFiles(files);
  await downloadBlob(zipped, `${basename}.zip`, "application/zip");
}

const SCOPE_BASENAMES = {
  recents: "recents",
  all: "all-chats",
  history: "unsloth-chats",
  archived: "unsloth-archived-chats",
} as const;

// "recents" = chats outside projects; "all" adds project chats; "history" adds archived ones too.
export async function bulkExportConversationsByScope(
  scope: keyof typeof SCOPE_BASENAMES,
  format: ConvExportFormat,
  merged: boolean,
): Promise<void> {
  try {
    const listed = await listStoredChatThreads({
      includeArchived: scope === "history" || scope === "archived",
      ...(scope === "recents" ? { projectId: null } : {}),
    });
    const threads =
      scope === "archived" ? listed.filter((t) => t.archived) : listed;
    const ids = [...new Set(threads.map((t) => t.id))];
    if (ids.length === 0) {
      toast.info("No conversations to export.");
      return;
    }
    const ts = new Date().toISOString().slice(0, 10);
    const basename = `${SCOPE_BASENAMES[scope]}-${ts}`;
    if (merged) {
      await exportBulkConversationsMerged(ids, format, basename, threads);
    } else {
      await exportBulkConversationsSeparate(ids, format, basename, threads);
    }
  } catch (error) {
    if (!isDownloadCancelled(error)) {
      toast.error("Export failed.");
    }
  }
}

// One JSONL line per conversation, string-only content: the training tab detects this as ChatML natively and it works with train-on-completions masking. Images are dropped.

export type FineTuneMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null;
  reasoning_content?: string;
  tool_calls?: OAIToolCall[];
  tool_call_id?: string;
  name?: string;
};

const FINE_TUNE_ROLES = new Set(["system", "user", "assistant"]);

function messageToPlainText(msg: {
  content: unknown;
  attachments?: unknown;
}): string {
  const parts: string[] = [];
  // Only attachment text is unwrapped; message bodies may quote the wrapper.
  const collect = (blocks: unknown, fromAttachment = false) => {
    const normalize = fromAttachment
      ? unwrapPastedTextContent
      : (text: string) => text;
    if (typeof blocks === "string") {
      if (blocks.trim()) parts.push(normalize(blocks));
      return;
    }
    if (!Array.isArray(blocks)) return;
    for (const b of blocks) {
      if (!b || typeof b !== "object") {
        continue;
      }
      const block = b as Record<string, unknown>;
      if (block.type === "text" && typeof block.text === "string" && block.text) {
        parts.push(normalize(block.text));
      }
    }
  };
  collect(msg.content);
  if (Array.isArray(msg.attachments)) {
    for (const attachment of msg.attachments as Array<{ content?: unknown }>) {
      collect(attachment?.content, true);
    }
  }
  return parts.join("\n\n").trim();
}

function mergeSameRoleTurns(turns: FineTuneMessage[]): FineTuneMessage[] {
  const merged: FineTuneMessage[] = [];
  for (const turn of turns) {
    const last = merged[merged.length - 1];
    // Tool calls and their results stay separate messages.
    if (last && last.role === turn.role && turn.role !== "tool" && !last.tool_calls) {
      last.content = [last.content, turn.content].filter(Boolean).join("\n\n");
      const reasoning = [last.reasoning_content, turn.reasoning_content].filter(Boolean);
      if (reasoning.length > 0) last.reasoning_content = reasoning.join("\n\n");
      if (turn.tool_calls) last.tool_calls = turn.tool_calls;
    } else {
      merged.push({ ...turn });
    }
  }
  return merged;
}

const AGENT_STEPS = new Set(["reasoning", "thinking", "tool-call"]);

const hasAgentSteps = (content: unknown): content is { type: string }[] =>
  Array.isArray(content) && content.some((b) => AGENT_STEPS.has(b?.type));

/** An assistant message as its reply, reasoning, tool calls and their results. */
function assistantAgentTurns(msg: {
  role: unknown;
  content: { type: string }[];
  attachments?: unknown;
}): FineTuneMessage[] {
  const messages = messageToOpenAI(
    { ...msg, content: msg.content.filter(Boolean).map(trainingToolPart) },
    { reasoningField: true },
  );
  return messages.flatMap((m, index): FineTuneMessage[] => {
    if (m.role === "tool") return [m];
    if (m.role !== "assistant") return [];
    const content = withoutSourceMarks(m.content ?? "").trim();
    // A call that never got a result cannot be trained on. Ids can repeat across
    // rounds, so only the results that follow this turn answer its calls.
    const results: Array<string | undefined> = [];
    for (const next of messages.slice(index + 1)) {
      if (next.role !== "tool") break;
      results.push(next.tool_call_id);
    }
    const calls = (m.tool_calls ?? []).filter((call) => {
      const at = results.indexOf(call.id);
      if (at >= 0) results.splice(at, 1);
      return at >= 0;
    });
    if (!content && calls.length === 0) return [];
    return [
      {
        role: "assistant",
        // DeepSeek templates skip the calls of a turn whose content is a string.
        content: content || null,
        ...(m.reasoning_content
          ? { reasoning_content: withoutSourceMarks(m.reasoning_content) }
          : {}),
        ...(calls.length > 0 ? { tool_calls: calls } : {}),
      },
    ];
  });
}

/** Merges same-role turns and drops leading assistant and trailing non-assistant turns. */
function messagesToFineTuneTurns(
  messages: Array<{ role: unknown; content: unknown; attachments?: unknown }>,
  keepAgentSteps: boolean,
): { turns: FineTuneMessage[] | null; mediaOnlyExchanges: number } {
  const raw: FineTuneMessage[] = [];
  let dropExchange = false;
  let mediaOnlyExchanges = 0;
  let previousRole: string | undefined;
  for (const msg of messages) {
    const role = msg.role as FineTuneMessage["role"];
    if (!FINE_TUNE_ROLES.has(role)) continue;
    const text = messageToPlainText(msg);
    const content = role === "assistant" ? withoutSourceMarks(text).trim() : text;
    // Any assistant turn, even one without text, answers the prompts before it.
    if (role === "user" && previousRole === "assistant") dropExchange = false;
    if (role !== "system") previousRole = role;
    // A reply to a media-only prompt would become the target of the previous text prompt.
    if (role === "user" && !content && !dropExchange) {
      for (let i = raw.length - 1; i >= 0 && raw[i].role !== "assistant"; i--) {
        if (raw[i].role === "user") raw.splice(i, 1);
      }
      dropExchange = true;
      mediaOnlyExchanges += 1;
    }
    if (dropExchange && role !== "system") continue;
    if (keepAgentSteps && role === "assistant" && hasAgentSteps(msg.content)) {
      raw.push(...assistantAgentTurns({ ...msg, content: msg.content }));
      continue;
    }
    if (!content) continue;
    raw.push({ role, content });
  }
  const firstUser = raw.findIndex((t) => t.role === "user");
  if (firstUser === -1) return { turns: null, mediaOnlyExchanges };
  const turns = mergeSameRoleTurns(
    raw.filter((t, i) => i >= firstUser || t.role === "system"),
  );
  // A conversation must end on a reply, not on a tool call or its result.
  while (
    turns.length > 0 &&
    (turns[turns.length - 1].role !== "assistant" || turns[turns.length - 1].tool_calls)
  ) {
    const { tool_calls, reasoning_content, content } = turns.pop()!;
    // Keep what the reply said before a call it never followed up on.
    if (tool_calls && content) {
      turns.push({ role: "assistant", content, ...(reasoning_content ? { reasoning_content } : {}) });
    }
  }
  const hasUser = turns.some((t) => t.role === "user");
  const hasAssistant = turns.some((t) => t.role === "assistant");
  return { turns: hasUser && hasAssistant ? turns : null, mediaOnlyExchanges };
}

export type FineTuneExportResult = {
  lines: string[];
  conversations: number;
  skipped: number;
  mediaOnlyExchanges: number;
};

export type FineTuneFormat = "openai" | "sharegpt" | "alpaca";

const SHAREGPT_FROM: Record<Exclude<FineTuneMessage["role"], "tool">, string> = {
  system: "system",
  user: "human",
  assistant: "gpt",
};

/** Alpaca is single-turn: each user/assistant pair becomes its own record. */
function turnsToFineTuneLines(
  turns: FineTuneMessage[],
  format: FineTuneFormat,
): string[] {
  if (format === "sharegpt") {
    return [
      JSON.stringify({
        conversations: turns.map((t) => ({
          from: SHAREGPT_FROM[t.role as keyof typeof SHAREGPT_FROM],
          value: t.content ?? "",
        })),
      }),
    ];
  }
  if (format === "alpaca") {
    const lines: string[] = [];
    const context: string[] = [];
    let system = "";
    let pendingUser: string | null = null;
    for (const t of turns) {
      const text = t.content ?? "";
      if (t.role === "system") {
        system = system ? `${system}\n\n${text}` : text;
        continue;
      }
      if (t.role === "user") {
        pendingUser = text;
        continue;
      }
      if (pendingUser === null) continue;
      const inputParts = [];
      if (system) inputParts.push(system);
      if (context.length > 0) inputParts.push(context.join("\n"));
      lines.push(
        JSON.stringify({
          instruction: pendingUser,
          input: inputParts.join("\n\n"),
          output: text,
        }),
      );
      context.push(`User: ${pendingUser}`, `Assistant: ${text}`);
      pendingUser = null;
    }
    return lines;
  }
  return [JSON.stringify({ messages: turns })];
}

export async function buildFineTuneJsonl(
  format: FineTuneFormat = "openai",
): Promise<FineTuneExportResult> {
  const threads = await listStoredChatThreads({ includeArchived: false });
  const ids = [...new Set(threads.map((t) => t.id))];
  const lines: string[] = [];
  let conversations = 0;
  let skipped = 0;
  let mediaOnlyExchanges = 0;
  const read = readAhead(ids);
  for (const id of ids) {
    const { raw, instructions, liveBranch } = await read(id);
    // A character chat's turns only make sense with its cards and hidden turns, which this format lacks.
    if (characterChatTranscript(raw)) {
      skipped += 1;
      continue;
    }
    const hasParentIds = raw.some(
      (m) => (m as { parentId?: unknown }).parentId != null,
    );
    // exclude sibling retries because alternate replies would corrupt training targets
    const ordered = hasParentIds
      ? (orderByParentChain(raw, {
          includeSiblings: false,
          headId: branchHeadId(id, liveBranch, raw),
        }) as typeof raw)
      : raw;
    // ShareGPT and Alpaca have no shape for tool calls, so they stay text only.
    const { turns, mediaOnlyExchanges: mediaOnly } = messagesToFineTuneTurns(
      [...instructions, ...ordered],
      format === "openai",
    );
    const converted = turns ? turnsToFineTuneLines(turns, format) : [];
    mediaOnlyExchanges += mediaOnly;
    if (converted.length === 0) {
      skipped += 1;
      continue;
    }
    conversations += 1;
    lines.push(...converted);
  }
  return { lines, conversations, skipped, mediaOnlyExchanges };
}

/** Download the fine-tuning JSONL; returns the conversation count. */
export async function exportFineTuneJsonl(
  format: FineTuneFormat = "openai",
): Promise<number> {
  const { lines, conversations, skipped, mediaOnlyExchanges } =
    await buildFineTuneJsonl(format);
  if (conversations === 0) {
    toast.info("No chats with a user and assistant exchange to export.");
    return 0;
  }
  const suffix = format === "openai" ? "" : `-${format}`;
  await downloadBlob(
    ndjsonBody(lines),
    `chat-finetune${suffix}-${exportTs()}.jsonl`,
    "application/x-ndjson",
  );
  const notes: string[] = [];
  if (skipped > 0) {
    notes.push(`${skipped} without a full exchange skipped`);
  }
  if (mediaOnlyExchanges > 0) {
    notes.push(
      `${mediaOnlyExchanges} media-only exchange${mediaOnlyExchanges === 1 ? "" : "s"} left out`,
    );
  }
  if (notes.length > 0) {
    toast.success(
      `Exported ${conversations} conversation${conversations === 1 ? "" : "s"} (${notes.join(", ")}).`,
    );
  }
  return conversations;
}

function exportPromptTrainingJsonl(entry: PromptEntry): Promise<void> {
  const record = {
    conversations: [
      { from: "human", value: entry.text },
      { from: "gpt", value: "" },
    ],
  };
  return downloadBlob(
    ndjsonBody([JSON.stringify(record)]),
    `${sanitizeFilename(entry.name)}-training.jsonl`,
    "application/x-ndjson",
  );
}

function exportPromptsTrainingJsonl(entries: PromptEntry[]): Promise<void> {
  const lines = entries
    .map((e) =>
      JSON.stringify({
        conversations: [
          { from: "human", value: e.text },
          { from: "gpt", value: "" },
        ],
      }),
    );
  return downloadBlob(ndjsonBody(lines), "prompts-training.jsonl", "application/x-ndjson");
}

function exportListTrainingJsonl(entry: PromptListEntry): Promise<void> {
  const conversations = entry.items.flatMap((text) => [
    { from: "human", value: text },
    { from: "gpt", value: "" },
  ]);
  return downloadBlob(
    ndjsonBody([JSON.stringify({ conversations })]),
    `${sanitizeFilename(entry.name)}-training.jsonl`,
    "application/x-ndjson",
  );
}

function exportListsTrainingJsonl(entries: PromptListEntry[]): Promise<void> {
  const lines = entries
    .map((e) => {
      const conversations = e.items.flatMap((text) => [
        { from: "human", value: text },
        { from: "gpt", value: "" },
      ]);
      return JSON.stringify({ conversations });
    });
  return downloadBlob(ndjsonBody(lines), "prompt-lists-training.jsonl", "application/x-ndjson");
}

async function importPromptsFromText(text: string, isCsv: boolean): Promise<{ count: number; skipped: number }> {
  const entries: PromptEntry[] = [];
  let skipped = 0;
  if (isCsv) {
    const rows = parseCsv(text).slice(1);
    for (const cells of rows) {
      const name = cells[0]?.trim();
      const promptText = cells[1]?.trim();
      if (promptText) {
        entries.push({
          id: newId(),
          name: name || "Imported",
          text: promptText,
          createdAt: now(),
          updatedAt: now(),
        });
      }
    }
  } else {
    for (const raw of text.split("\n")) {
      const line = raw.trim();
      if (!line) continue;
      try {
        const obj = JSON.parse(line) as Record<string, unknown>;
        if (typeof obj.text === "string" && obj.text.trim()) {
          entries.push({
            id: newId(),
            name: typeof obj.name === "string" ? obj.name || "Imported" : "Imported",
            text: obj.text.trim(),
            createdAt: now(),
            updatedAt: now(),
          });
        } else {
          skipped++;
        }
      } catch {
        skipped++;
      }
    }
  }
  if (entries.length > 0) await bulkSavePromptEntries(entries);
  return { count: entries.length, skipped };
}

// Both tabs share one Import button: Studio's own exports go to their tab, anything else to the open one.
function importTab(text: string, isCsv: boolean, openTab: Tab): Tab {
  if (isCsv) {
    const [header = []] = parseCsv(text.split(/[\r\n]/, 1)[0]);
    const columns = header.map((cell) => cell.trim().toLowerCase()).join(",");
    if (columns === PROMPTS_CSV_HEADER) return "prompts";
    if (columns === PROMPT_LIST_CSV_HEADER || columns === PROMPT_LISTS_CSV_HEADER) return "lists";
    return openTab;
  }
  try {
    const record = JSON.parse(text.split("\n").find((line) => line.trim()) ?? "") as Record<string, unknown>;
    const isPrompt = typeof record.text === "string";
    if (isPrompt !== Array.isArray(record.items)) return isPrompt ? "prompts" : "lists";
  } catch {
    /* */
  }
  return openTab;
}

async function importListsFromText(text: string, isCsv: boolean): Promise<{ count: number; skipped: number }> {
  const lists: PromptListEntry[] = [];
  let skipped = 0;
  if (isCsv) {
    const [header = [], ...rows] = parseCsv(text);
    const numbered = header.map((cell) => cell.trim().toLowerCase()).join(",") === PROMPT_LISTS_CSV_HEADER;
    const listMap = new Map<string, { name: string; items: Array<{ order: number; text: string }> }>();
    for (const row of rows) {
      const cells = numbered ? row.slice(1) : row;
      const listName = cells[0]?.trim();
      const promptText = cells[2];
      if (listName && promptText?.trim()) {
        const order = parseInt(cells[1] ?? "0", 10) || 0;
        const key = numbered ? row[0] : listName;
        if (!listMap.has(key)) listMap.set(key, { name: listName, items: [] });
        listMap.get(key)!.items.push({ order, text: promptText });
      }
    }
    for (const { name, items } of listMap.values()) {
      const sorted = items.sort((a, b) => a.order - b.order).map((x) => x.text);
      if (sorted.length > 0) {
        lists.push({
          id: newId(),
          name,
          items: sorted,
          createdAt: now(),
          updatedAt: now(),
        });
      }
    }
  } else {
    for (const raw of text.split("\n")) {
      const line = raw.trim();
      if (!line) continue;
      try {
        const obj = JSON.parse(line) as Record<string, unknown>;
        if (Array.isArray(obj.items) && obj.items.length > 0) {
          const items = (obj.items as unknown[]).filter(
            (x): x is string => typeof x === "string" && x.trim().length > 0,
          );
          if (items.length > 0) {
            lists.push({
              id: newId(),
              name: typeof obj.name === "string" ? obj.name || "Imported" : "Imported",
              items,
              createdAt: now(),
              updatedAt: now(),
            });
          } else {
            skipped++;
          }
        } else {
          skipped++;
        }
      } catch {
        skipped++;
      }
    }
  }
  if (lists.length > 0) await bulkSavePromptLists(lists);
  return { count: lists.length, skipped };
}

async function importCollectionFromText(text: string): Promise<{ prompts: number; lists: number }> {
  const entries: PromptEntry[] = [];
  const listEntries: PromptListEntry[] = [];
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    try {
      const obj = JSON.parse(line) as Record<string, unknown>;
      if (obj.type === "prompt" && typeof obj.text === "string" && obj.text.trim()) {
        entries.push({
          id: newId(),
          name: typeof obj.name === "string" ? obj.name || "Imported" : "Imported",
          text: obj.text.trim(),
          createdAt: now(),
          updatedAt: now(),
        });
      } else if (obj.type === "prompt_list" && Array.isArray(obj.items) && obj.items.length > 0) {
        const items = (obj.items as unknown[]).filter(
          (x): x is string => typeof x === "string" && x.trim().length > 0,
        );
        if (items.length > 0) {
          listEntries.push({
            id: newId(),
            name: typeof obj.name === "string" ? obj.name || "Imported" : "Imported",
            items,
            createdAt: now(),
            updatedAt: now(),
          });
        }
      }
    } catch {
      /* */
    }
  }
  if (entries.length > 0) await bulkSavePromptEntries(entries);
  if (listEntries.length > 0) await bulkSavePromptLists(listEntries);
  return { prompts: entries.length, lists: listEntries.length };
}

type ExportScope = "single" | "training";
type ExportFormat = "jsonl" | "csv";

type ExportModalCtx =
  | { kind: "prompt"; entry: PromptEntry }
  | { kind: "list"; entry: PromptListEntry }
  | { kind: "bulk"; tab: Tab; prompts: PromptEntry[]; lists: PromptListEntry[] };

function ExportModal({
  ctx,
  onClose,
}: {
  ctx: ExportModalCtx;
  onClose: () => void;
}): ReactElement {
  const [scope, setScope] = useState<ExportScope>("single");
  const [format, setFormat] = useState<ExportFormat>("jsonl");

  const csvAvailable = scope === "single";

  useEffect(() => {
    if (!csvAvailable) setFormat("jsonl");
  }, [csvAvailable]);

  const handleExport = useCallback(async () => {
    try {
      if (ctx.kind === "prompt") {
        if (scope === "training") await exportPromptTrainingJsonl(ctx.entry);
        else if (format === "csv") await exportPromptCsv(ctx.entry);
        else await exportPromptJsonl(ctx.entry);
      } else if (ctx.kind === "list") {
        if (scope === "training") await exportListTrainingJsonl(ctx.entry);
        else if (format === "csv") await exportListCsv(ctx.entry);
        else await exportListJsonl(ctx.entry);
      } else {
        const { tab, prompts, lists } = ctx;
        if (scope === "training") {
          if (tab === "prompts") {
            if (prompts.length === 0) { toast.info("No prompts to export"); return; }
            await exportPromptsTrainingJsonl(prompts);
          } else {
            if (lists.length === 0) { toast.info("No prompt lists to export"); return; }
            await exportListsTrainingJsonl(lists);
          }
        } else if (tab === "prompts") {
          if (prompts.length === 0) { toast.info("No prompts to export"); return; }
          if (format === "csv") await exportAllPromptsCsv(prompts);
          else await exportAllPromptsJsonl(prompts);
        } else {
          if (lists.length === 0) { toast.info("No prompt lists to export"); return; }
          if (format === "csv") await exportAllListsCsv(lists);
          else await exportAllListsJsonl(lists);
        }
      }
      onClose();
    } catch (error) {
      if (!isDownloadCancelled(error)) {
        toast.error("Could not save export.", {
          description: error instanceof Error ? error.message : String(error),
        });
      }
    }
  }, [ctx, scope, format, onClose]);

  const singleLabel =
    ctx.kind === "prompt"
      ? "Single Prompt"
      : ctx.kind === "list"
        ? "Prompt List"
        : ctx.kind === "bulk" && ctx.tab === "prompts"
          ? "All Prompts"
          : "All Prompt Lists";

  const singleDesc =
    ctx.kind === "prompt"
      ? "Export raw prompt name and text"
      : ctx.kind === "list"
        ? "Export list name and all prompt items"
        : ctx.kind === "bulk" && ctx.tab === "prompts"
          ? "One JSONL or CSV record per saved prompt"
          : "One JSONL or CSV record per saved list";

  return (
    <Dialog open onOpenChange={onClose}>
      <DialogContent className="sm:max-w-[calc(520px*var(--ui-space-scale,1))] gap-0 p-0 overflow-hidden">
        <div className="flex flex-col gap-5 p-6">
          <DialogTitle className="text-base font-semibold tracking-tight">Export</DialogTitle>
          <DialogDescription className="sr-only">Choose export type and format.</DialogDescription>

          <div className="flex flex-col gap-2">
            <p className="text-ui-11 font-semibold uppercase tracking-wider text-muted-foreground/60">
              Export as
            </p>
            <div className="flex flex-col gap-2">
              <label
                className={cn(
                  "flex w-full cursor-pointer items-center gap-3 rounded-lg border px-4 py-3 transition-all",
                  scope === "single"
                    ? "border-ring-strong bg-wash-5"
                    : "border-border/60 hover:border-border hover:bg-muted/30",
                )}
              >
                <input
                  type="radio"
                  name="export-scope"
                  value="single"
                  checked={scope === "single"}
                  onChange={() => setScope("single")}
                  className="accent-primary shrink-0"
                />
                <div className="min-w-0">
                  <p className="text-sm font-semibold leading-none">{singleLabel}</p>
                  <p className="mt-1 text-xs text-muted-foreground">{singleDesc}</p>
                </div>
              </label>

              <label
                className={cn(
                  "flex w-full cursor-pointer items-start gap-3 rounded-lg border px-4 py-3 transition-all",
                  scope === "training"
                    ? "border-ring-strong bg-wash-5"
                    : "border-border/60 hover:border-border hover:bg-muted/30",
                )}
              >
                <input
                  type="radio"
                  name="export-scope"
                  value="training"
                  checked={scope === "training"}
                  onChange={() => setScope("training")}
                  className="mt-0.5 accent-primary shrink-0"
                />
                <div className="min-w-0 flex-1">
                  <p className="text-sm font-semibold leading-none">Training Style</p>
                  <p className="mt-1 text-xs text-muted-foreground">
                    ShareGPT format for Unsloth fine-tuning
                  </p>
                  <code className="mt-2 block w-full truncate rounded-full bg-muted px-2 py-1 font-mono text-ui-10 text-muted-foreground/60">
                    {`{"conversations":[{"from":"human","value":"..."},{"from":"gpt","value":""}]}`}
                  </code>
                </div>
              </label>
            </div>
          </div>

          <div className="flex flex-col gap-2">
            <p className="text-ui-11 font-semibold uppercase tracking-wider text-muted-foreground/60">
              Format
            </p>
            <div className="flex items-center gap-1 self-start rounded-full bg-muted/60 p-1">
              {(["jsonl", "csv"] as ExportFormat[]).map((f) => {
                const disabled = f === "csv" && !csvAvailable;
                return (
                  <label
                    key={f}
                    className={cn(
                      "select-none rounded-full px-6 py-1.5 text-xs font-semibold uppercase tracking-wide transition-all",
                      disabled
                        ? "cursor-not-allowed opacity-40 text-muted-foreground"
                        : "cursor-pointer",
                      format === f && !disabled
                        ? "bg-background text-foreground shadow-sm ring-1 ring-border/40"
                        : !disabled && "text-muted-foreground hover:text-foreground",
                    )}
                  >
                    <input
                      type="radio"
                      name="export-format"
                      value={f}
                      checked={format === f}
                      onChange={() => { if (!disabled) setFormat(f); }}
                      disabled={disabled}
                      className="sr-only"
                    />
                    {f.toUpperCase()}
                  </label>
                );
              })}
            </div>
            {!csvAvailable && (
              <p className="text-xs text-muted-foreground/60">
                CSV is not available for this export type
              </p>
            )}
          </div>
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-border/50 px-6 py-4">
          <Button variant="ghost" size="sm" onClick={onClose}>
            Cancel
          </Button>
          <Button size="sm" onClick={handleExport}>
            <HugeiconsIcon icon={Download01Icon} className="mr-1.5 size-3.5" />
            Download
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}

// Drafts live in the parent so switching rows never drops typed text.
type PromptDraft = { name: string; text: string };
type ListDraft = { name: string; items: string[] };

// Factories, not constants, so resets never share a mutable `items` array.
const emptyPromptDraft = (): PromptDraft => ({ name: "", text: "" });
const emptyListDraft = (): ListDraft => ({ name: "", items: ["", ""] });

// One textarea per item scales badly (2000 items took 36s), so large lists defer the editor.
const EDITOR_ROW_LIMIT = 100;

function relativeTime(ts: number): string {
  const secs = Math.max(0, Math.round((Date.now() - ts) / 1000));
  if (secs < 60) return "just now";
  const mins = Math.round(secs / 60);
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.round(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.round(hours / 24);
  if (days < 30) return `${days}d ago`;
  return new Date(ts).toLocaleDateString();
}

// `current` drives the roving tabindex, keeping the rail one tab stop.
const RailRow = memo(function RailRow({
  id,
  title,
  text,
  selected,
  current,
  dirty,
  badge,
  pinned,
  onSelect,
}: {
  id: string;
  title: string;
  text: string;
  selected: boolean;
  current: boolean;
  dirty: boolean;
  badge?: string;
  pinned: boolean;
  onSelect: (id: string) => void;
}): ReactElement {
  return (
    <button
      type="button"
      data-rail-row=""
      tabIndex={current ? 0 : -1}
      aria-current={selected ? "true" : undefined}
      onClick={() => onSelect(id)}
      className={cn(
        "w-full rounded-md px-2.5 py-2 text-left transition-colors border",
        "focus-visible:ring-1 focus-visible:ring-ring outline-none",
        selected
          ? "bg-muted/70 border-border"
          : "border-transparent hover:bg-muted/40",
      )}
    >
      <div className="flex items-center gap-1.5">
        {pinned && (
          <HugeiconsIcon icon={BookmarkIcon} className="size-3 shrink-0 fill-primary text-primary" />
        )}
        <span className="flex-1 truncate text-xs font-medium tracking-tight">{title}</span>
        {dirty && (
          <span className="size-1.5 shrink-0 rounded-full bg-primary" title="Unsaved changes" />
        )}
        {badge && (
          <span className="shrink-0 rounded-full bg-muted px-1.5 text-ui-11 tabular-nums text-muted-foreground">
            {badge}
          </span>
        )}
      </div>
      <p className="mt-0.5 truncate text-ui-11 text-muted-foreground/70">
        {text.replace(/\s+/g, " ").trim()}
      </p>
    </button>
  );
});

// Its own component, so a closed dialog does not walk the list on each letter typed in the composer.
const RailRows = memo(function RailRows({
  entries,
  drafts,
  pinnedIds,
  selectedId,
  composing,
  onSelect,
}: {
  entries: Array<PromptEntry | PromptListEntry>;
  drafts: ReadonlyMap<string, unknown>;
  pinnedIds: string[];
  selectedId: string | null;
  composing: boolean;
  onSelect: (id: string) => void;
}): ReactElement {
  return (
    <>
      {entries.map((entry) => (
        <RailRow
          key={entry.id}
          id={entry.id}
          title={entry.name}
          text={"items" in entry ? (entry.items[0] ?? "") : entry.text}
          badge={
            "items" in entry
              ? String(entry.items.length)
              : entry.kind
                ? KIND_LABEL[entry.kind]
                : undefined
          }
          selected={!composing && entry.id === selectedId}
          current={entry.id === selectedId}
          dirty={drafts.has(entry.id)}
          pinned={pinnedIds.includes(entry.id)}
          onSelect={onSelect}
        />
      ))}
    </>
  );
});

function EmptyDetail({
  icon,
  title,
  hint,
  onClearSearch,
}: {
  icon: ReactElement;
  title: string;
  hint?: string;
  onClearSearch?: () => void;
}): ReactElement {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-3 text-center">
      <div className="flex size-12 items-center justify-center rounded-lg bg-muted/60">{icon}</div>
      <div className="flex flex-col gap-1">
        <p className="text-sm font-medium text-muted-foreground">{title}</p>
        {hint && <p className="text-xs text-muted-foreground/60">{hint}</p>}
        {onClearSearch && (
          <button type="button" onClick={onClearSearch} className="text-xs text-primary hover:underline">
            Clear search
          </button>
        )}
      </div>
    </div>
  );
}

function UnsavedDeleteConfirm({
  open,
  onOpenChange,
  kind,
  name,
  onConfirm,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  kind: "prompt" | "list";
  name: string;
  onConfirm: () => void;
}): ReactElement {
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>
            Delete {kind} with unsaved changes
          </AlertDialogTitle>
          <AlertDialogDescription>
            <span className="font-medium text-foreground">&quot;{name}&quot;</span> has
            unsaved edits. Deleting discards the saved {kind} and those edits together.
            This cannot be undone.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction variant="destructive" onClick={onConfirm}>
            Delete
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

function PromptDetail({
  entry,
  draft,
  onDraftChange,
  onUse,
  onExport,
  onRefresh,
  onDeleted,
  onSaved,
  pending,
  runMutation,
}: {
  entry: PromptEntry;
  draft: PromptDraft | undefined;
  onDraftChange: (draft: PromptDraft | undefined) => void;
  onUse: (text: string) => void;
  onExport: (entry: PromptEntry) => void;
  onRefresh: () => Promise<void>;
  onDeleted: (deletedId: string) => void;
  onSaved: (submitted: PromptDraft) => void;
  pending: boolean;
  runMutation: (id: string, fn: () => Promise<void>) => Promise<void>;
}): ReactElement {
  const pinnedPromptIds = usePlusMenuPrefsStore((s) => s.pinnedPromptIds);
  const togglePinnedPrompt = usePlusMenuPrefsStore((s) => s.togglePinnedPrompt);
  const isPinned = pinnedPromptIds.includes(entry.id);
  const [preview, setPreview] = useState(false);
  const [confirmingDelete, setConfirmingDelete] = useState(false);

  const name = draft?.name ?? entry.name;
  const text = draft?.text ?? entry.text;
  const dirty = draft !== undefined;

  const update = useCallback(
    (patch: Partial<PromptDraft>) => {
      const next = { name, text, ...patch };
      if (next.name === entry.name && next.text === entry.text) onDraftChange(undefined);
      else onDraftChange(next);
    },
    [name, text, entry.name, entry.text, onDraftChange],
  );

  // Lock lives in the parent: this pane unmounts on row switch and PUT can land after DELETE.
  const handleSave = useCallback(async () => {
    const trimText = text.trim();
    if (!trimText) return;
    const submitted: PromptDraft = { name, text };
    await runMutation(lockKey("prompt", entry.id), async () => {
      try {
        await savePromptEntry({
          ...entry,
          name: name.trim() || "Untitled Prompt",
          text: trimText,
          updatedAt: now(),
        });
        // Refresh before dropping the draft, or the old text flashes.
        await onRefresh();
        onSaved(submitted);
      } catch (err) {
        toast.error("Could not save prompt", {
          description: err instanceof Error ? err.message : "Please try again.",
        });
      }
    });
  }, [entry, name, text, onSaved, onRefresh, runMutation]);

  const handleDelete = useCallback(async () => {
    await runMutation(lockKey("prompt", entry.id), async () => {
      try {
        await deletePromptEntry(entry.id);
      } catch (err) {
        toast.error("Could not delete prompt", {
          description: err instanceof Error ? err.message : "Please try again.",
        });
        return;
      }
      onDraftChange(undefined);
      // Refresh first, or the selection pass can reselect the deleted row.
      await onRefresh();
      // Parent clears only if this row is still selected.
      onDeleted(entry.id);
    });
  }, [entry.id, onDraftChange, onDeleted, onRefresh, runMutation]);

  // Export what the pane shows, normalised as saving would.
  const exportValue: PromptEntry = dirty
    ? { ...entry, name: name.trim() || "Untitled Prompt", text: text.trim() }
    : entry;

  return (
    <>
    <div className="flex h-full min-h-0 flex-col gap-3">
      <input
        value={name}
        onChange={(e) => update({ name: e.target.value })}
        placeholder="Prompt name..."
        className="w-full shrink-0 rounded-full border-0 bg-background/80 px-3 py-2 text-sm font-medium ring-1 ring-border/60 outline-none focus:ring-ring transition-shadow"
      />
      {preview ? (
        <MarkdownPreview
          markdown={text}
          className="min-h-0 max-h-none flex-1 rounded-xl border-border/60 bg-background/40 p-3 text-sm"
        />
      ) : (
        <textarea
          data-chat-prompt=""
          value={text}
          onChange={(e) => update({ text: e.target.value })}
          placeholder="Prompt text..."
          className="min-h-0 flex-1 w-full resize-none rounded-xl border-0 bg-background/80 px-3 py-2.5 text-sm ring-1 ring-border/60 outline-none focus:ring-ring transition-shadow leading-relaxed"
        />
      )}
      <div className="flex shrink-0 items-center gap-2 text-ui-11 text-muted-foreground/70">
        <span className="tabular-nums">{text.length.toLocaleString()} characters</span>
        <span className="text-muted-foreground/30">·</span>
        <span>updated {relativeTime(entry.updatedAt)}</span>
        {dirty && (
          <>
            <span className="text-muted-foreground/30">·</span>
            <span className="text-primary">unsaved changes</span>
          </>
        )}
      </div>
      <div className="flex shrink-0 flex-wrap items-center gap-1 border-t border-border/50 pt-3">
        <button
          type="button"
          onClick={() => togglePinnedPrompt(entry.id)}
          className={cn(
            "flex h-8 w-8 items-center justify-center rounded-full transition-colors",
            isPinned
              ? "text-foreground hover:bg-wash-10"
              : "text-muted-foreground hover:bg-muted hover:text-foreground",
          )}
          title={isPinned ? "Unpin from + menu" : "Pin to + menu"}
        >
          <HugeiconsIcon icon={BookmarkIcon} className={cn("size-4", isPinned && "fill-primary")} />
        </button>
        <button
          type="button"
          onClick={() => onExport(exportValue)}
          className="flex h-8 w-8 items-center justify-center rounded-full text-muted-foreground hover:bg-muted hover:text-foreground transition-colors"
          title="Export"
        >
          <HugeiconsIcon icon={Download01Icon} className="size-4" />
        </button>
        <button
          type="button"
          disabled={pending}
          onClick={() => (dirty ? setConfirmingDelete(true) : void handleDelete())}
          className="flex h-8 w-8 items-center justify-center rounded-full text-muted-foreground hover:bg-destructive/10 hover:text-destructive transition-colors disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-transparent disabled:hover:text-muted-foreground"
          title="Delete"
        >
          <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-4" />
        </button>
        <div className="flex-1" />
        {dirty && (
          <Button size="sm" variant="ghost" onClick={() => onDraftChange(undefined)}>
            <HugeiconsIcon icon={UndoIcon} className="size-3.5 mr-1" />Revert
          </Button>
        )}
        <Button size="sm" variant="outline" onClick={() => setPreview((v) => !v)}>
          {preview ? (
            <><HugeiconsIcon icon={Edit03Icon} className="size-3.5 mr-1" />Edit</>
          ) : (
            <><HugeiconsIcon icon={ViewIcon} className="size-3.5 mr-1" />Preview</>
          )}
        </Button>
        <Button size="sm" variant="outline" disabled={pending || !dirty || !text.trim()} onClick={handleSave}>
          <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="size-3.5 mr-1" />Save
        </Button>
        <Button size="sm" onClick={() => onUse(text)} disabled={!text.trim()}>
          <PlayIcon className="size-3 mr-1" />Use
        </Button>
      </div>
    </div>
    <UnsavedDeleteConfirm
      open={confirmingDelete}
      onOpenChange={setConfirmingDelete}
      kind="prompt"
      name={name.trim() || "Untitled Prompt"}
      onConfirm={() => {
        setConfirmingDelete(false);
        void handleDelete();
      }}
    />
    </>
  );
}

// Creates have no id for the lock; the ref is the authority. Call above the New forms.
function useCreateGuard(): {
  creating: boolean;
  create: (fn: () => Promise<void>) => Promise<void>;
} {
  const creatingRef = useRef(false);
  const [creating, setCreating] = useState(false);
  const create = useCallback(async (fn: () => Promise<void>) => {
    if (creatingRef.current) return;
    creatingRef.current = true;
    setCreating(true);
    try {
      await fn();
    } finally {
      creatingRef.current = false;
      setCreating(false);
    }
  }, []);
  return { creating, create };
}

function NewPromptForm({
  draft,
  onDraftChange,
  onClose,
  onRefresh,
  onCreated,
  creating,
  create,
}: {
  draft: PromptDraft;
  onDraftChange: (draft: PromptDraft) => void;
  onClose: () => void;
  onRefresh: () => Promise<void>;
  onCreated: (id: string, submitted: PromptDraft, fromOpenForm: boolean) => void;
  creating: boolean;
  create: (fn: () => Promise<void>) => Promise<void>;
}): ReactElement {
  const { name, text } = draft;
  const setName = (value: string) => onDraftChange({ ...draft, name: value });
  const setText = (value: string) => onDraftChange({ ...draft, text: value });
  // Set in setup, not just at the ref: StrictMode replays setup/cleanup.
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const handleSave = useCallback(
    () =>
      create(async () => {
        const trimText = text.trim();
        if (!trimText) return;
        const ts = now();
        const id = newId();
        const submitted: PromptDraft = { name, text };
        try {
          await savePromptEntry({
            id,
            name: name.trim() || "Untitled Prompt",
            text: trimText,
            createdAt: ts,
            updatedAt: ts,
          });
        } catch (err) {
          toast.error("Could not create prompt", {
            description: err instanceof Error ? err.message : "Please try again.",
          });
          return;
        }
        // Await the refresh first, or selection bounces off the new id.
        await onRefresh();
        onCreated(id, submitted, mounted.current);
      }),
    [name, text, create, onRefresh, onCreated],
  );

  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      <p className="shrink-0 text-xs font-semibold text-muted-foreground">New Prompt</p>
      <input
        value={name}
        onChange={(e) => setName(e.target.value)}
        placeholder="Prompt name (optional)..."
        autoFocus
        className="w-full shrink-0 rounded-full border-0 bg-background/80 px-3 py-2 text-sm font-medium ring-1 ring-border/60 outline-none focus:ring-ring transition-shadow"
      />
      <textarea
        data-chat-prompt=""
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Write your prompt here..."
        className="min-h-0 flex-1 w-full resize-none rounded-xl border-0 bg-background/80 px-3 py-2.5 text-sm ring-1 ring-border/60 outline-none focus:ring-ring transition-shadow leading-relaxed"
      />
      <div className="flex shrink-0 flex-wrap gap-2 justify-end border-t border-border/50 pt-3">
        <Button size="sm" variant="ghost" onClick={onClose}>
          <HugeiconsIcon icon={Cancel01Icon} className="size-3.5 mr-1" />Cancel
        </Button>
        <Button size="sm" onClick={handleSave} disabled={creating || !text.trim()}>
          <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="size-3.5 mr-1" />Save Prompt
        </Button>
      </div>
    </div>
  );
}

function PromptListDetail({
  entry,
  draft,
  onDraftChange,
  onRunList,
  onExport,
  onRefresh,
  onDeleted,
  onSaved,
  pending,
  runMutation,
}: {
  entry: PromptListEntry;
  draft: ListDraft | undefined;
  onDraftChange: (draft: ListDraft | undefined) => void;
  onRunList?: (items: string[]) => void;
  onExport: (entry: PromptListEntry) => void;
  onRefresh: () => Promise<void>;
  onDeleted: (deletedId: string) => void;
  onSaved: (submitted: ListDraft) => void;
  pending: boolean;
  runMutation: (id: string, fn: () => Promise<void>) => Promise<void>;
}): ReactElement {
  const pinnedListIds = usePlusMenuPrefsStore((s) => s.pinnedListIds);
  const togglePinnedList = usePlusMenuPrefsStore((s) => s.togglePinnedList);
  const isPinned = pinnedListIds.includes(entry.id);
  const [preview, setPreview] = useState(false);
  const [confirmingDelete, setConfirmingDelete] = useState(false);

  const name = draft?.name ?? entry.name;
  const items = draft?.items ?? entry.items;
  // Latched per list so growing past the limit does not unmount the editor.
  const [editorMounted, setEditorMounted] = useState(
    () => items.length <= EDITOR_ROW_LIMIT,
  );
  const dirty = draft !== undefined;
  const savable = items.filter((t) => t.trim()).length > 0;

  const update = useCallback(
    (patch: Partial<ListDraft>) => {
      const next = { name, items, ...patch };
      const same =
        next.name === entry.name &&
        next.items.length === entry.items.length &&
        next.items.every((v, i) => v === entry.items[i]);
      if (same) onDraftChange(undefined);
      else onDraftChange(next);
    },
    [name, items, entry.name, entry.items, onDraftChange],
  );

  const handleSave = useCallback(async () => {
    const filtered = items.filter((t) => t.trim());
    if (filtered.length === 0) return;
    const submitted: ListDraft = { name, items };
    await runMutation(lockKey("list", entry.id), async () => {
      try {
        await savePromptList({
          ...entry,
          name: name.trim() || "Untitled List",
          items: filtered,
          updatedAt: now(),
        });
        await onRefresh();
        onSaved(submitted);
      } catch (err) {
        toast.error("Could not save list", {
          description: err instanceof Error ? err.message : "Please try again.",
        });
      }
    });
  }, [entry, name, items, onSaved, onRefresh, runMutation]);

  const handleDelete = useCallback(async () => {
    await runMutation(lockKey("list", entry.id), async () => {
      try {
        await deletePromptList(entry.id);
      } catch (err) {
        toast.error("Could not delete list", {
          description: err instanceof Error ? err.message : "Please try again.",
        });
        return;
      }
      onDraftChange(undefined);
      await onRefresh();
      onDeleted(entry.id);
    });
  }, [entry.id, onDraftChange, onDeleted, onRefresh, runMutation]);

  // Run what the editor shows, not stored items.
  const runnableItems = items.filter((t) => t.trim());

  const exportValue: PromptListEntry = dirty
    ? {
        ...entry,
        name: name.trim() || "Untitled List",
        items: items.filter((t) => t.trim()),
      }
    : entry;

  return (
    <>
    <div className="flex h-full min-h-0 flex-col gap-3">
      <input
        value={name}
        onChange={(e) => update({ name: e.target.value })}
        placeholder="List name..."
        className="w-full shrink-0 rounded-full border-0 bg-background/80 px-3 py-2 text-sm font-medium ring-1 ring-border/60 outline-none focus:ring-ring transition-shadow"
      />
      <p className="shrink-0 text-xs font-semibold text-muted-foreground">
        Prompts, loaded into the composer one at a time
      </p>
      <div className="min-h-0 flex-1 overflow-y-auto pr-1 flex flex-col gap-2">
        {editorMounted ? (
          <>
            <SortablePromptItems
              items={items}
              onChange={(next) => update({ items: next })}
              preview={preview}
            />
            {preview ? null : (
              <button
                type="button"
                onClick={() => update({ items: [...items, ""] })}
                className="flex items-center gap-1.5 self-start text-xs font-medium text-foreground hover:text-foreground/80 transition-colors"
              >
                <HugeiconsIcon icon={PlusSignIcon} className="size-3.5" />Add prompt
              </button>
            )}
          </>
        ) : (
          <>
            <div className="flex flex-col gap-1.5">
              {items.slice(0, 5).map((item, i) => (
                <p key={i} className="flex gap-2 text-xs leading-relaxed text-muted-foreground">
                  <span className="shrink-0 tabular-nums text-muted-foreground/40">{i + 1}.</span>
                  <span className="line-clamp-1">{item}</span>
                </p>
              ))}
            </div>
            <p className="text-ui-11 text-muted-foreground/60">
              {items.length - 5} more. Opening the editor for a list this long takes a
              while, so it waits for you.
            </p>
            <button
              type="button"
              onClick={() => setEditorMounted(true)}
              className="flex items-center gap-1.5 self-start text-xs font-medium text-foreground hover:text-foreground/80 transition-colors"
            >
              <HugeiconsIcon icon={Edit03Icon} className="size-3.5" />Edit all {items.length} prompts
            </button>
          </>
        )}
      </div>
      <div className="flex shrink-0 items-center gap-2 text-ui-11 text-muted-foreground/70">
        <span className="tabular-nums">{items.length} prompts</span>
        <span className="text-muted-foreground/30">·</span>
        <span>updated {relativeTime(entry.updatedAt)}</span>
        {dirty && (
          <>
            <span className="text-muted-foreground/30">·</span>
            <span className="text-primary">unsaved changes</span>
          </>
        )}
      </div>
      <div className="flex shrink-0 flex-wrap items-center gap-1 border-t border-border/50 pt-3">
        <button
          type="button"
          onClick={() => togglePinnedList(entry.id)}
          className={cn(
            "flex h-8 w-8 items-center justify-center rounded-full transition-colors",
            isPinned
              ? "text-foreground hover:bg-wash-10"
              : "text-muted-foreground hover:bg-muted hover:text-foreground",
          )}
          title={isPinned ? "Unpin from + menu" : "Pin to + menu"}
        >
          <HugeiconsIcon icon={BookmarkIcon} className={cn("size-4", isPinned && "fill-primary")} />
        </button>
        <button
          type="button"
          onClick={() => onExport(exportValue)}
          className="flex h-8 w-8 items-center justify-center rounded-full text-muted-foreground hover:bg-muted hover:text-foreground transition-colors"
          title="Export"
        >
          <HugeiconsIcon icon={Download01Icon} className="size-4" />
        </button>
        <button
          type="button"
          disabled={pending}
          onClick={() => (dirty ? setConfirmingDelete(true) : void handleDelete())}
          className="flex h-8 w-8 items-center justify-center rounded-full text-muted-foreground hover:bg-destructive/10 hover:text-destructive transition-colors disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-transparent disabled:hover:text-muted-foreground"
          title="Delete"
        >
          <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-4" />
        </button>
        <div className="flex-1" />
        {dirty && (
          <Button size="sm" variant="ghost" onClick={() => onDraftChange(undefined)}>
            <HugeiconsIcon icon={UndoIcon} className="size-3.5 mr-1" />Revert
          </Button>
        )}
        {editorMounted && (
          <Button size="sm" variant="outline" onClick={() => setPreview((v) => !v)}>
            {preview ? (
              <><HugeiconsIcon icon={Edit03Icon} className="size-3.5 mr-1" />Edit</>
            ) : (
              <><HugeiconsIcon icon={ViewIcon} className="size-3.5 mr-1" />Preview</>
            )}
          </Button>
        )}
        <Button size="sm" variant="outline" disabled={pending || !dirty || !savable} onClick={handleSave}>
          <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="size-3.5 mr-1" />Save
        </Button>
        {onRunList && (
          <Button size="sm" onClick={() => onRunList(runnableItems)} disabled={runnableItems.length === 0}>
            <PlayIcon className="size-3 mr-1" />Run
          </Button>
        )}
      </div>
    </div>
    <UnsavedDeleteConfirm
      open={confirmingDelete}
      onOpenChange={setConfirmingDelete}
      kind="list"
      name={name.trim() || "Untitled List"}
      onConfirm={() => {
        setConfirmingDelete(false);
        void handleDelete();
      }}
    />
    </>
  );
}

function NewPromptListForm({
  draft,
  onDraftChange,
  onClose,
  onRefresh,
  onCreated,
  creating,
  create,
}: {
  draft: ListDraft;
  onDraftChange: (draft: ListDraft) => void;
  onClose: () => void;
  onRefresh: () => Promise<void>;
  onCreated: (id: string, submitted: ListDraft, fromOpenForm: boolean) => void;
  creating: boolean;
  create: (fn: () => Promise<void>) => Promise<void>;
}): ReactElement {
  const { name, items } = draft;
  const setName = (value: string) => onDraftChange({ ...draft, name: value });
  const setItems = (value: string[]) => onDraftChange({ ...draft, items: value });
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const handleSave = useCallback(
    () =>
      create(async () => {
        const filtered = items.filter((t) => t.trim());
        if (filtered.length === 0) return;
        const ts = now();
        const id = newId();
        const submitted: ListDraft = { name, items };
        try {
          await savePromptList({
            id,
            name: name.trim() || "Untitled List",
            items: filtered,
            createdAt: ts,
            updatedAt: ts,
          });
        } catch (err) {
          toast.error("Could not create list", {
            description: err instanceof Error ? err.message : "Please try again.",
          });
          return;
        }
        await onRefresh();
        onCreated(id, submitted, mounted.current);
      }),
    [name, items, create, onRefresh, onCreated],
  );

  const addItem = () => setItems([...items, ""]);

  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      <p className="shrink-0 text-xs font-semibold text-muted-foreground">New Prompt List</p>
      <input
        value={name}
        onChange={(e) => setName(e.target.value)}
        placeholder="List name..."
        autoFocus
        className="w-full shrink-0 rounded-full border-0 bg-background/80 px-3 py-2 text-sm font-medium ring-1 ring-border/60 outline-none focus:ring-ring transition-shadow"
      />
      <p className="shrink-0 text-xs font-semibold text-muted-foreground">
        Prompts, loaded into the composer one at a time
      </p>
      <div className="min-h-0 flex-1 overflow-y-auto pr-1 flex flex-col gap-2">
        <SortablePromptItems items={items} onChange={setItems} minItems={1} />
        <button
          type="button"
          onClick={addItem}
          className="flex items-center gap-1.5 self-start text-xs font-medium text-foreground hover:text-foreground/80 transition-colors"
        >
          <HugeiconsIcon icon={PlusSignIcon} className="size-3.5" />Add another prompt
        </button>
      </div>
      <div className="flex shrink-0 flex-wrap gap-2 justify-end border-t border-border/50 pt-3">
        <Button size="sm" variant="ghost" onClick={onClose}>
          <HugeiconsIcon icon={Cancel01Icon} className="size-3.5 mr-1" />Cancel
        </Button>
        <Button
          size="sm"
          onClick={handleSave}
          disabled={creating || items.filter((t) => t.trim()).length === 0}
        >
          <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="size-3.5 mr-1" />Save Prompt List
        </Button>
      </div>
    </div>
  );
}

type Tab = "prompts" | "lists";

const KIND_LABEL: Record<PromptKind, string> = {
  image: "Image",
  video: "Video",
  audio: "Speech",
  music: "Music",
};

export function PromptStorageDialog({
  open,
  onOpenChange,
  onUse,
  onRunList,
  kind = null,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onUse: (text: string) => void;
  onRunList?: (items: string[]) => void;
  kind?: PromptKind | null;
}): ReactElement {
  const [activeTab, setActiveTab] = useState<Tab>("prompts");
  const [showNewPrompt, setShowNewPrompt] = useState(false);
  const [showNewList, setShowNewList] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [showSuggestions, setShowSuggestions] = useState(false);
  const [exportCtx, setExportCtx] = useState<ExportModalCtx | null>(null);
  const importRef = useRef<HTMLInputElement>(null);
  const pinnedPromptIds = usePlusMenuPrefsStore((s) => s.pinnedPromptIds);
  const pinnedListIds = usePlusMenuPrefsStore((s) => s.pinnedListIds);

  const [promptEntries, setPromptEntries] = useState<PromptEntry[]>([]);
  const [promptLists, setPromptLists] = useState<PromptListEntry[]>([]);
  const [selectedPromptId, setSelectedPromptId] = useState<string | null>(null);
  const [selectedListId, setSelectedListId] = useState<string | null>(null);
  // Maps, not objects: an id like "constructor" would hit the prototype.
  const [promptDrafts, setPromptDrafts] = useState<Map<string, PromptDraft>>(
    () => new Map(),
  );
  const [listDrafts, setListDrafts] = useState<Map<string, ListDraft>>(
    () => new Map(),
  );

  const [newPromptDraft, setNewPromptDraft] = useState<PromptDraft>(emptyPromptDraft);
  const [newListDraft, setNewListDraft] = useState<ListDraft>(emptyListDraft);
  const newPromptStarted =
    newPromptDraft.name.trim() !== "" || newPromptDraft.text.trim() !== "";
  const newListStarted =
    newListDraft.name.trim() !== "" || newListDraft.items.some((t) => t.trim() !== "");

  const setPromptDraft = useCallback((id: string, draft: PromptDraft | undefined) => {
    setPromptDrafts((prev) => {
      if (!draft) {
        if (!prev.has(id)) return prev;
        const next = new Map(prev);
        next.delete(id);
        return next;
      }
      return new Map(prev).set(id, draft);
    });
  }, []);

  const setListDraft = useCallback((id: string, draft: ListDraft | undefined) => {
    setListDrafts((prev) => {
      if (!draft) {
        if (!prev.has(id)) return prev;
        const next = new Map(prev);
        next.delete(id);
        return next;
      }
      return new Map(prev).set(id, draft);
    });
  }, []);

  // Locks live here because detail panes unmount on row switch; held until the request settles.
  const [mutatingIds, setMutatingIds] = useState<ReadonlySet<string>>(
    () => new Set<string>(),
  );
  // The ref is the authority: a functional updater may not run synchronously.
  const mutatingRef = useRef<ReadonlySet<string>>(new Set<string>());
  const runMutation = useCallback(
    async (id: string, fn: () => Promise<void>) => {
      const [held, started] = acquire(mutatingRef.current, id);
      if (!started) return;
      mutatingRef.current = held;
      setMutatingIds(held);
      try {
        await fn();
      } finally {
        mutatingRef.current = release(mutatingRef.current, id);
        setMutatingIds(mutatingRef.current);
      }
    },
    [],
  );

  // Above the New forms, or reopening New while a create is out mints a second id.
  const promptCreate = useCreateGuard();
  const listCreate = useCreateGuard();

  const clearPromptDraftIfSaved = useCallback(
    (id: string, submitted: PromptDraft) => {
      setPromptDrafts((prev) => {
        const current = prev.get(id);
        if (!current || !samePromptDraft(current, submitted)) return prev;
        const next = new Map(prev);
        next.delete(id);
        return next;
      });
    },
    [],
  );
  const clearListDraftIfSaved = useCallback(
    (id: string, submitted: ListDraft) => {
      setListDrafts((prev) => {
        const current = prev.get(id);
        if (!current || !sameListDraft(current, submitted)) return prev;
        const next = new Map(prev);
        next.delete(id);
        return next;
      });
    },
    [],
  );

  const refreshEntries = useCallback(async () => {
    try {
      const entries = await listPromptEntries();
      const away = (entry: PromptEntry) => Number((entry.kind ?? null) !== kind);
      setPromptEntries(entries.sort((a, b) => away(a) - away(b)));
    } catch {}
  }, [kind]);
  const refreshLists = useCallback(async () => {
    try { setPromptLists(await listPromptLists()); } catch {}
  }, []);

  useEffect(() => {
    if (open) {
      void refreshEntries();
      void refreshLists();
    }
  }, [open, refreshEntries, refreshLists]);

  // In the handler, not an effect, so no render pairs the new tab with the old query.
  const selectTab = useCallback((tab: Tab) => {
    setActiveTab(tab);
    setSearchQuery("");
    setShowSuggestions(false);
    setShowNewPrompt(false);
    setShowNewList(false);
  }, []);

  const selectPrompt = useCallback((id: string) => {
    setShowNewPrompt(false);
    setSelectedPromptId(id);
  }, []);
  const selectList = useCallback((id: string) => {
    setShowNewList(false);
    setSelectedListId(id);
  }, []);

  const selectCreatedPrompt = useCallback(
    (id: string, submitted: PromptDraft, fromOpenForm: boolean) => {
      setNewPromptDraft((prev) =>
        samePromptDraft(prev, submitted) ? emptyPromptDraft() : prev,
      );
      if (!fromOpenForm) return;
      setSearchQuery("");
      setSelectedPromptId(id);
      setShowNewPrompt(false);
    },
    [],
  );

  const selectCreatedList = useCallback(
    (id: string, submitted: ListDraft, fromOpenForm: boolean) => {
      setNewListDraft((prev) =>
        sameListDraft(prev, submitted) ? emptyListDraft() : prev,
      );
      if (!fromOpenForm) return;
      setSearchQuery("");
      setSelectedListId(id);
      setShowNewList(false);
    },
    [],
  );

  const listTerms = useMemo(() => searchTerms(searchQuery), [searchQuery]);

  const filteredPrompts = useMemo(() => {
    const all = promptEntries ?? [];
    if (listTerms.length === 0) return all;
    return all.filter((e) => haystackHasTerms(promptHaystack(e), listTerms));
  }, [promptEntries, listTerms]);

  const filteredLists = useMemo(() => {
    const all = promptLists ?? [];
    if (listTerms.length === 0) return all;
    return all.filter((e) => haystackHasTerms(listHaystack(e), listTerms));
  }, [promptLists, listTerms]);

  // During render, not an effect, to avoid painting a blank pane; visible tab only.
  if (activeTab === "prompts") {
    if (filteredPrompts.length === 0) {
      if (selectedPromptId !== null) setSelectedPromptId(null);
    } else if (!filteredPrompts.some((e) => e.id === selectedPromptId)) {
      setSelectedPromptId(filteredPrompts[0].id);
    }
  } else if (filteredLists.length === 0) {
    if (selectedListId !== null) setSelectedListId(null);
  } else if (!filteredLists.some((e) => e.id === selectedListId)) {
    setSelectedListId(filteredLists[0].id);
  }

  const selectedPrompt = useMemo(
    () => promptEntries.find((e) => e.id === selectedPromptId) ?? null,
    [promptEntries, selectedPromptId],
  );
  const selectedList = useMemo(
    () => promptLists.find((e) => e.id === selectedListId) ?? null,
    [promptLists, selectedListId],
  );

  const suggestions = useMemo(() => {
    if (listTerms.length === 0) return [];
    const source: { name: string }[] =
      activeTab === "prompts" ? (promptEntries ?? []) : (promptLists ?? []);
    return source
      .filter((e) => matchesSearch(listTerms, e.name))
      .slice(0, 7)
      .map((e) => e.name);
  }, [listTerms, activeTab, promptEntries, promptLists]);

  const handleUsePrompt = useCallback(
    (text: string) => {
      onUse(text);
      onOpenChange(false);
    },
    [onUse, onOpenChange],
  );

  const handleRailKeyDown = useCallback((e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const rows = Array.from(
      e.currentTarget.querySelectorAll<HTMLButtonElement>("[data-rail-row]"),
    );
    const at = rows.indexOf(document.activeElement as HTMLButtonElement);
    if (at < 0) return;
    const next = rows[at + (e.key === "ArrowDown" ? 1 : -1)];
    if (!next) return;
    e.preventDefault();
    next.focus();
    next.click();
  }, []);

  const handleImportFile = useCallback(
    async (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const text = await file.text();
      const isCsv = file.name.toLowerCase().endsWith(".csv");
      try {
        if (!isCsv) {
          const firstLine = text.split("\n").find((l) => l.trim());
          if (firstLine) {
            try {
              const probe = JSON.parse(firstLine) as Record<string, unknown>;
              if (probe.type === "prompt" || probe.type === "prompt_list") {
                const result = await importCollectionFromText(text);
                const total = result.prompts + result.lists;
                void refreshEntries();
                void refreshLists();
                if (total > 0) {
                  toast.success(`Imported ${total} item${total !== 1 ? "s" : ""}`, {
                    description: `${result.prompts} prompt${result.prompts !== 1 ? "s" : ""}, ${result.lists} list${result.lists !== 1 ? "s" : ""}`,
                  });
                } else {
                  toast.warning("No items imported", {
                    description: "The file may be empty or in an unsupported format.",
                  });
                }
                e.target.value = "";
                return;
              }
            } catch {
              /* */
            }
          }
        }

        let count = 0;
        let skipped = 0;
        const target = importTab(text, isCsv, activeTab);
        if (target === "prompts") {
          ({ count, skipped } = await importPromptsFromText(text, isCsv));
          void refreshEntries();
        } else {
          ({ count, skipped } = await importListsFromText(text, isCsv));
          void refreshLists();
        }
        if (count > 0) {
          const suffix = target === activeTab ? "" : ` into ${target === "lists" ? "Prompt Lists" : "Saved Prompts"}`;
          toast.success(`Imported ${count} item${count !== 1 ? "s" : ""}${suffix}`, {
            description: skipped > 0 ? `${skipped} line${skipped !== 1 ? "s" : ""} skipped (unrecognised format)` : undefined,
          });
        } else {
          toast.warning("No items imported", {
            description: skipped > 0
              ? `${skipped} line${skipped !== 1 ? "s" : ""} could not be parsed.`
              : "The file may be empty or in an unsupported format.",
          });
        }
      } catch {
        toast.error("Import failed", { description: "Could not parse the file." });
      }
      e.target.value = "";
    },
    [activeTab, refreshEntries, refreshLists],
  );

  const bulkExportDisabled =
    (activeTab === "prompts" ? (promptEntries?.length ?? 0) : (promptLists?.length ?? 0)) === 0;

  const openBulkExport = useCallback(() => {
    setExportCtx({
      kind: "bulk",
      tab: activeTab,
      prompts: promptEntries ?? [],
      lists: promptLists ?? [],
    });
  }, [activeTab, promptEntries, promptLists]);

  return (
    <>
      <Dialog open={open} onOpenChange={onOpenChange}>
        <DialogContent showCloseButton={false} className="sm:max-w-[min(1100px,88vw)] max-h-[94dvh] flex flex-col gap-0 p-0 overflow-hidden">
          <DialogHeader className="px-6 pt-5 pb-4 shrink-0 border-b border-border/50">
            <div className="flex items-center gap-3">
              <div className="flex-1 min-w-0">
                <DialogTitle className="text-base font-semibold tracking-tight">
                  Prompt Storage
                </DialogTitle>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  Save and reuse prompts across conversations
                </p>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <input
                  ref={importRef}
                  type="file"
                  accept=".jsonl,.json,.csv"
                  className="hidden"
                  onChange={handleImportFile}
                />
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => importRef.current?.click()}
                  className="gap-1.5 text-xs"
                  title="Import from JSONL, CSV, or collection JSONL"
                >
                  <HugeiconsIcon icon={Upload01Icon} className="size-3.5" />
                  Import
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  disabled={bulkExportDisabled}
                  onClick={openBulkExport}
                  className="gap-1.5 text-xs"
                >
                  <HugeiconsIcon icon={Download01Icon} className="size-3.5" />
                  Export
                </Button>
                <div className="ml-1 h-5 w-px bg-border/60 shrink-0" />
                <DialogClose asChild>
                  <Button variant="ghost" size="icon-sm">
                    <HugeiconsIcon icon={Cancel01Icon} className="size-4" />
                    <span className="sr-only">Close</span>
                  </Button>
                </DialogClose>
              </div>
            </div>
            <DialogDescription className="sr-only">
              Save and manage reusable prompts and prompt lists.
            </DialogDescription>
          </DialogHeader>

          {/* WebKit glass: z-10 keeps inline suggestions above the editor grid. */}
          <div className="relative z-10 px-6 pt-4 pb-3 shrink-0 flex flex-col gap-3">
            <div className="flex items-center gap-1 self-start rounded-full bg-muted/60 p-1">
              {(["prompts", "lists"] as Tab[]).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => selectTab(tab)}
                  className={cn(
                    "rounded-full px-4 py-1.5 text-xs font-medium transition-all",
                    activeTab === tab
                      ? "bg-background text-foreground shadow-sm ring-1 ring-border/40"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  {tab === "prompts" ? "Saved Prompts" : "Prompt Lists"}
                </button>
              ))}
            </div>

            <div className="relative">
              <HugeiconsIcon icon={Search01Icon} strokeWidth={1.75} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 size-3.5 text-muted-foreground/60" />
              <input
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onFocus={() => setShowSuggestions(true)}
                onBlur={() => setTimeout(() => setShowSuggestions(false), 150)}
                placeholder={`Search ${activeTab === "prompts" ? "prompts by name or text" : "prompt lists by name"}…`}
                className="w-full rounded-full border-0 bg-muted/50 pl-9 pr-3 py-2 text-sm outline-none focus:ring-1 focus:ring-ring placeholder:text-muted-foreground/60 transition-shadow"
              />
              {showSuggestions && searchQuery.trim() !== "" && suggestions.length > 0 && (
                <div className="dropdown-surface absolute top-full left-0 right-0 z-50 mt-1 rounded-xl border border-border/60 bg-popover shadow-lg overflow-hidden">
                  {suggestions.map((name) => (
                    <button
                      key={name}
                      type="button"
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={() => { setSearchQuery(name); setShowSuggestions(false); }}
                      className="flex w-full items-center gap-2.5 px-3 py-2 text-sm hover:bg-accent hover:text-accent-foreground transition-colors text-left"
                    >
                      <HugeiconsIcon icon={Search01Icon} strokeWidth={1.75} className="size-3 shrink-0 text-muted-foreground/60" />
                      <span className="truncate">{name}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>

          <div className="flex-1 min-h-0 overflow-y-auto px-4 sm:px-6 pb-4 sm:pb-6 grid gap-2 sm:gap-4 grid-cols-1 grid-rows-[minmax(132px,30%)_minmax(272px,1fr)] sm:grid-cols-[200px_minmax(0,1fr)] sm:grid-rows-1 lg:grid-cols-[248px_minmax(0,1fr)]">
            <div className="flex min-h-[calc(132px*var(--ui-space-scale,1))] flex-col gap-2 rounded-xl border border-border/50 bg-muted/20 p-2">
              <button
                type="button"
                onClick={() => {
                  if (activeTab === "prompts") setShowNewPrompt(true);
                  else setShowNewList(true);
                }}
                className="btn-fill flex shrink-0 items-center justify-center gap-1.5 rounded-full border border-transparent px-3 py-2 text-xs font-medium text-muted-foreground hover:text-foreground transition-all"
              >
                <HugeiconsIcon icon={PlusSignIcon} className="size-3.5" />
                {activeTab === "prompts" ? "New prompt" : "New prompt list"}
                {(activeTab === "prompts" ? newPromptStarted : newListStarted) && (
                  <span
                    className="size-1.5 shrink-0 rounded-full bg-primary"
                    title="Unsaved draft"
                  />
                )}
              </button>

              <div
                role="group"
                aria-label={activeTab === "prompts" ? "Saved prompts" : "Prompt lists"}
                onKeyDown={handleRailKeyDown}
                className="min-h-0 flex-1 overflow-y-auto flex flex-col gap-0.5"
              >
                {activeTab === "prompts" && (
                  <RailRows
                    entries={filteredPrompts}
                    drafts={promptDrafts}
                    pinnedIds={pinnedPromptIds}
                    selectedId={selectedPromptId}
                    composing={showNewPrompt}
                    onSelect={selectPrompt}
                  />
                )}

                {activeTab === "lists" && (
                  <RailRows
                    entries={filteredLists}
                    drafts={listDrafts}
                    pinnedIds={pinnedListIds}
                    selectedId={selectedListId}
                    composing={showNewList}
                    onSelect={selectList}
                  />
                )}

                {activeTab === "prompts" && filteredPrompts.length === 0 && (
                  <p className="px-2 py-6 text-center text-ui-11 text-muted-foreground/60">
                    {searchQuery.trim() ? "No prompts match" : "No saved prompts yet"}
                  </p>
                )}
                {activeTab === "lists" && filteredLists.length === 0 && (
                  <p className="px-2 py-6 text-center text-ui-11 text-muted-foreground/60">
                    {searchQuery.trim() ? "No lists match" : "No prompt lists yet"}
                  </p>
                )}
              </div>

              <p className="shrink-0 px-1 pb-0.5 text-ui-11 tabular-nums text-muted-foreground/50">
                {activeTab === "prompts"
                  ? `${filteredPrompts.length} of ${promptEntries.length} prompts`
                  : `${filteredLists.length} of ${promptLists.length} lists`}
              </p>
            </div>

            <div className="min-h-[calc(272px*var(--ui-space-scale,1))] rounded-xl border border-border/60 bg-card p-4">
              {activeTab === "prompts" &&
                (showNewPrompt ? (
                  <NewPromptForm
                    draft={newPromptDraft}
                    onDraftChange={setNewPromptDraft}
                    onClose={() => {
                      setNewPromptDraft(emptyPromptDraft());
                      setShowNewPrompt(false);
                    }}
                    onRefresh={refreshEntries}
                    onCreated={selectCreatedPrompt}
                    creating={promptCreate.creating}
                    create={promptCreate.create}
                  />
                ) : selectedPrompt ? (
                  <PromptDetail
                    key={selectedPrompt.id}
                    entry={selectedPrompt}
                    draft={promptDrafts.get(selectedPrompt.id)}
                    onDraftChange={(d) => setPromptDraft(selectedPrompt.id, d)}
                    onUse={handleUsePrompt}
                    onExport={(e) => setExportCtx({ kind: "prompt", entry: e })}
                    onRefresh={refreshEntries}
                    onDeleted={(deletedId) =>
                      setSelectedPromptId((prev) => (prev === deletedId ? null : prev))
                    }
                    onSaved={(submitted) =>
                      clearPromptDraftIfSaved(selectedPrompt.id, submitted)
                    }
                    pending={mutatingIds.has(lockKey("prompt", selectedPrompt.id))}
                    runMutation={runMutation}
                  />
                ) : (
                  <EmptyDetail
                    icon={<HugeiconsIcon icon={BookmarkIcon} className="size-5 text-muted-foreground/40" />}
                    title={searchQuery.trim() ? `No prompts match “${searchQuery}”` : "No saved prompts yet"}
                    hint={searchQuery.trim() ? undefined : "Save prompts you use often for quick reuse"}
                    onClearSearch={searchQuery.trim() ? () => setSearchQuery("") : undefined}
                  />
                ))}

              {activeTab === "lists" &&
                (showNewList ? (
                  <NewPromptListForm
                    draft={newListDraft}
                    onDraftChange={setNewListDraft}
                    onClose={() => {
                      setNewListDraft(emptyListDraft());
                      setShowNewList(false);
                    }}
                    onRefresh={refreshLists}
                    onCreated={selectCreatedList}
                    creating={listCreate.creating}
                    create={listCreate.create}
                  />
                ) : selectedList ? (
                  <PromptListDetail
                    key={selectedList.id}
                    entry={selectedList}
                    draft={listDrafts.get(selectedList.id)}
                    onDraftChange={(d) => setListDraft(selectedList.id, d)}
                    onRunList={onRunList}
                    onExport={(e) => setExportCtx({ kind: "list", entry: e })}
                    onRefresh={refreshLists}
                    onDeleted={(deletedId) =>
                      setSelectedListId((prev) => (prev === deletedId ? null : prev))
                    }
                    onSaved={(submitted) =>
                      clearListDraftIfSaved(selectedList.id, submitted)
                    }
                    pending={mutatingIds.has(lockKey("list", selectedList.id))}
                    runMutation={runMutation}
                  />
                ) : (
                  <EmptyDetail
                    icon={<HugeiconsIcon icon={LeftToRightListBulletIcon} className="size-5 text-muted-foreground/40" />}
                    title={searchQuery.trim() ? `No prompt lists match “${searchQuery}”` : "No prompt lists yet"}
                    hint={searchQuery.trim() ? undefined : "A prompt list queues a sequence of prompts for quick reuse"}
                    onClearSearch={searchQuery.trim() ? () => setSearchQuery("") : undefined}
                  />
                ))}
            </div>
          </div>
        </DialogContent>
      </Dialog>

      {exportCtx && (
        <ExportModal ctx={exportCtx} onClose={() => setExportCtx(null)} />
      )}
    </>
  );
}
