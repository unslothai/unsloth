// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Nodes } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import { getCodeFilename } from "../../../components/assistant-ui/code-filename.ts";
import {
  IMAGE_SENTINEL_TOOLS,
  SANDBOX_FILE_TOOLS,
  type SandboxFile,
  isSandboxToolResult,
} from "../../../components/assistant-ui/sandbox-files.ts";
import {
  foldSearchText,
  matchesSearch,
  searchTerms,
} from "../../../lib/search-match.ts";
import { isRenderableRenderHtmlToolPart } from "../artifacts/html-fences.ts";
import { getArtifactFilename } from "../artifacts/types.ts";
import { userPromptText } from "../utils/rewind.ts";

export type ChatFileKind = "code" | "html" | "image" | "file";

type FilePrompt = { id: string; text: string };

type FileLocation =
  | { partIndex: number; blockIndex: number; blockCount: number }
  | { partIndex: number; toolCallId?: string };

export type ChatFile = {
  id: string;
  name: string;
  kind: ChatFileKind;
  /** null: in the chat folder, but no message names it (uploaded, or written by a tool that did not list it). */
  messageId: string | null;
  location?: FileLocation;
  prompt: FilePrompt | null;
  text?: string;
  dataUrl?: string;
  sizeBytes?: number;
  sandbox?: { sessionId: string; name: string };
};

/** The chat folder listing (`GET /api/inference/sandbox/{id}`). */
export type ChatFolder = { sessionId: string; files: readonly SandboxFile[] };

type PartLike = {
  type?: string;
  text?: unknown;
  image?: unknown;
  toolName?: string;
  toolCallId?: string;
  args?: unknown;
  result?: unknown;
};

type MessageLike = {
  id: string;
  role: string;
  content: readonly unknown[];
};

const IMAGE_EXT = /\.(png|jpe?g|gif|webp|bmp|avif|svg)$/i;
const EXTENSION_QUERY = /^\.[\w-]+(?:\.[\w-]+)*$/;
// Cheap gate before parsing: a fence opener or an indented code line.
const MAY_HOLD_CODE_RE = /```|~~~|^(?: {4}|\t)/m;

type CodeBlock = { language: string | null; source: string };

// Reopened chats re-import messages as new objects, so cache by text (LRU, bounded by entries and chars).
export const FENCE_CACHE_MAX_ENTRIES = 1024;
export const FENCE_CACHE_MAX_CHARS = 2_000_000;
const fenceCache = new Map<
  string,
  { blocks: readonly CodeBlock[]; chars: number }
>();
let fenceCacheChars = 0;

/** Test hook. */
export function fenceCacheStats(): { keys: string[]; chars: number } {
  return { keys: [...fenceCache.keys()], chars: fenceCacheChars };
}

export function clearFenceCache(): void {
  fenceCache.clear();
  fenceCacheChars = 0;
}

function cachedCodeFences(markdown: string): readonly CodeBlock[] {
  const hit = fenceCache.get(markdown);
  if (hit) {
    fenceCache.delete(markdown);
    fenceCache.set(markdown, hit);
    return hit.blocks;
  }
  const blocks = parseCodeFences(markdown);
  const chars = blocks.reduce(
    (sum, block) => sum + block.source.length + (block.language?.length ?? 0),
    markdown.length,
  );
  if (chars > FENCE_CACHE_MAX_CHARS) {
    return blocks;
  }
  fenceCache.set(markdown, { blocks, chars });
  fenceCacheChars += chars;
  for (const [key, entry] of fenceCache) {
    if (
      fenceCache.size <= FENCE_CACHE_MAX_ENTRIES &&
      fenceCacheChars <= FENCE_CACHE_MAX_CHARS
    ) {
      break;
    }
    fenceCache.delete(key);
    fenceCacheChars -= entry.chars;
  }
  return blocks;
}

/** Code blocks as the renderer sees them (CommonMark: lists, indentation, CRLF). */
export function extractCodeFences(markdown: string): CodeBlock[] {
  if (!MAY_HOLD_CODE_RE.test(markdown)) {
    return [];
  }
  return cachedCodeFences(markdown).map((block) => ({ ...block }));
}

function parseCodeFences(markdown: string): CodeBlock[] {
  const blocks: CodeBlock[] = [];
  const visit = (node: Nodes) => {
    if (node.type === "code") {
      if (node.value.trim()) {
        blocks.push({ language: node.lang ?? null, source: node.value });
      }
      return;
    }
    if ("children" in node) {
      node.children.forEach(visit);
    }
  };
  visit(fromMarkdown(markdown));
  return blocks;
}

function baseName(path: string): string {
  return path.slice(path.lastIndexOf("/") + 1) || path;
}

function extFromMime(mime: string): string {
  const sub = mime
    .split("/")[1]
    ?.split(/[+;]/)[0]
    ?.toLowerCase()
    .replace(/[^a-z0-9]/g, "");
  return sub === "jpeg" ? "jpg" : sub || "png";
}

// `next` resumes each name's suffix search: `used` only grows, so the result is unchanged and linear.
function uniqueName(
  name: string,
  used: Set<string>,
  next: Map<string, number>,
): string {
  const dot = name.lastIndexOf(".");
  let n = next.get(name) ?? 2;
  let candidate = name;
  while (used.has(candidate)) {
    candidate =
      dot > 0 ? `${name.slice(0, dot)}-${n}${name.slice(dot)}` : `${name}-${n}`;
    n += 1;
  }
  next.set(name, n);
  used.add(candidate);
  return candidate;
}

type Found = Omit<ChatFile, "prompt">;

const messageCache = new WeakMap<object, Found[]>();
const promptCache = new WeakMap<MessageLike, FilePrompt>();

function filePrompt(message: MessageLike): FilePrompt {
  const cached = promptCache.get(message);
  if (cached) return cached;
  const prompt = { id: message.id, text: userPromptText(message.content) };
  promptCache.set(message, prompt);
  return prompt;
}

function sandboxFound(
  id: string,
  messageId: string | null,
  sessionId: string,
  name: string,
  location?: FileLocation,
): Found {
  return {
    id,
    name: baseName(name),
    kind: IMAGE_EXT.test(name) ? "image" : "file",
    messageId,
    location,
    sandbox: { sessionId, name },
  };
}

function collectMessageFiles(message: MessageLike): Found[] {
  const cached = messageCache.get(message);
  if (cached) return cached;
  const found: Found[] = [];
  message.content.forEach((raw, partIndex) => {
    const part = raw as PartLike;
    const base = `${message.id}:${partIndex}`;
    if (part.type === "text" && typeof part.text === "string") {
      const blocks = extractCodeFences(part.text);
      blocks.forEach((block, blockIndex) => {
        const isHtml = block.language?.toLowerCase() === "html";
        found.push({
          id: `${base}:${blockIndex}`,
          name: isHtml ? "snippet.html" : getCodeFilename(block.language),
          kind: isHtml ? "html" : "code",
          messageId: message.id,
          location: { partIndex, blockIndex, blockCount: blocks.length },
          text: block.source,
        });
      });
      return;
    }
    // Data URLs only: a remote URL's download link can navigate Studio away instead of saving.
    const dataImage =
      part.type === "image" && typeof part.image === "string"
        ? /^data:(image\/[^;,]+)[;,]/.exec(part.image)
        : null;
    if (dataImage && typeof part.image === "string") {
      const mime = dataImage[1];
      found.push({
        id: base,
        name: `generated-image.${extFromMime(mime)}`,
        kind: "image",
        messageId: message.id,
        location: { partIndex },
        dataUrl: part.image,
      });
      return;
    }
    if (part.type !== "tool-call") return;
    const toolName = part.toolName ?? "";
    const location = { partIndex, toolCallId: part.toolCallId };
    if (isRenderableRenderHtmlToolPart(part)) {
      const args = (part.args ?? {}) as { code?: unknown; title?: unknown };
      if (typeof args.code !== "string" || !args.code.trim()) return;
      const title =
        typeof args.title === "string" && args.title.trim()
          ? args.title
          : "page";
      found.push({
        id: base,
        name: getArtifactFilename({ title }),
        kind: "html",
        messageId: message.id,
        location,
        text: args.code,
      });
      return;
    }
    const result = part.result;
    if (
      (SANDBOX_FILE_TOOLS.has(toolName) ||
        IMAGE_SENTINEL_TOOLS.has(toolName)) &&
      // Hosted code execution plots live with the provider, not in the chat folder.
      toolName !== "code_execution" &&
      isSandboxToolResult(result)
    ) {
      const { sessionId } = result;
      const { images, files } = result as unknown as {
        images: unknown[];
        files?: { name: string }[] | null;
      };
      const names = [
        ...(files ?? []).map((entry) => entry.name),
        ...images.filter((entry): entry is string => typeof entry === "string"),
      ];
      names.forEach((name, index) => {
        found.push(
          sandboxFound(`${base}:${index}`, message.id, sessionId, name, location),
        );
      });
      return;
    }
    if (
      toolName === "image_generation" &&
      result &&
      typeof result === "object" &&
      typeof (result as { image_b64?: unknown }).image_b64 === "string"
    ) {
      const { image_b64, image_mime } = result as {
        image_b64: string;
        image_mime?: unknown;
      };
      const mime = typeof image_mime === "string" ? image_mime : "image/png";
      found.push({
        id: base,
        name: `generated-image.${extFromMime(mime)}`,
        kind: "image",
        messageId: message.id,
        location,
        dataUrl: `data:${mime};base64,${image_b64}`,
      });
    }
  });
  messageCache.set(message, found);
  return found;
}

/**
 * Name files at first sight, but show a repeated sandbox path under the latest
 * prompt that referenced it. Folder scans cannot establish which prompt wrote a file.
 */
export function collectChatFiles(
  messages: readonly MessageLike[],
  folders: readonly ChatFolder[] = [],
): ChatFile[] {
  const files = new Map<string, ChatFile>();
  const used = new Set<string>();
  const next = new Map<string, number>();
  const add = (file: Found, prompt: FilePrompt | null) => {
    const key = file.sandbox
      ? `sandbox:${file.sandbox.sessionId}\u0000${file.sandbox.name}`
      : `message:${file.id}`;
    const previous = files.get(key);
    if (
      previous &&
      (file.messageId === null || previous.messageId === file.messageId)
    ) {
      return previous;
    }
    // Keep the first position within a prompt, even across multiple tool calls.
    if (previous && previous.prompt?.id !== prompt?.id) {
      files.delete(key);
    }
    const collected: ChatFile = {
      ...file,
      id: previous?.id ?? file.id,
      name: previous?.name ?? uniqueName(file.name, used, next),
      prompt,
    };
    files.set(key, collected);
    return collected;
  };
  let user: MessageLike | null = null;
  for (const message of messages) {
    if (message.role === "user") {
      user = message;
    } else if (message.role === "assistant") {
      const found = collectMessageFiles(message);
      if (found.length) {
        const prompt = user ? filePrompt(user) : null;
        for (const file of found) {
          add(file, prompt);
        }
      }
    }
  }
  for (const folder of folders) {
    for (const { name, size } of folder.files) {
      const file = add(
        sandboxFound(
          `folder:${folder.sessionId}:${name}`,
          null,
          folder.sessionId,
          name,
        ),
        null,
      );
      if (size !== null) {
        file.sizeBytes = size;
      }
    }
  }
  return [...files.values()];
}

export type ChatFileGroup = {
  promptId: string | null;
  promptText: string;
  files: ChatFile[];
};

export function groupChatFiles(
  files: readonly ChatFile[],
  query: string,
  newestFirst: boolean,
): ChatFileGroup[] {
  const groups = new Map<string | null, ChatFileGroup>();
  for (const file of files) {
    const promptId = file.prompt?.id ?? null;
    let group = groups.get(promptId);
    if (!group) {
      group = { promptId, promptText: file.prompt?.text ?? "", files: [] };
      groups.set(promptId, group);
    }
    group.files.push(file);
  }
  // Files first: in a coding chat the snippets would bury what was actually made.
  for (const group of groups.values()) {
    group.files = [
      ...group.files.filter((file) => file.kind !== "code"),
      ...group.files.filter((file) => file.kind === "code"),
    ];
  }
  const ungrouped = groups.get(null);
  groups.delete(null);
  const ordered = [...groups.values()];
  if (newestFirst) ordered.reverse();
  if (ungrouped) ordered.push(ungrouped);

  const terms = searchTerms(query);
  if (terms.length === 0) {
    return ordered;
  }
  const extension =
    terms.length === 1 && EXTENSION_QUERY.test(terms[0]) ? terms[0] : null;
  return ordered.flatMap((group) => {
    if (!extension && matchesSearch(terms, group.promptText)) {
      return [group];
    }
    // The sandbox path keeps the extension a renamed duplicate loses (archive.tar-2.gz).
    const matches = group.files.filter((file) =>
      extension
        ? foldSearchText(file.name).endsWith(extension) ||
          foldSearchText(file.sandbox?.name ?? "").endsWith(extension)
        : matchesSearch(terms, file.name, file.sandbox?.name),
    );
    return matches.length ? [{ ...group, files: matches }] : [];
  });
}

export function settledMessageCount(thread: {
  isRunning: boolean;
  messages: readonly unknown[];
}): number {
  return thread.isRunning
    ? Math.max(0, thread.messages.length - 1)
    : thread.messages.length;
}

type Schedule = (run: () => void) => void;

const idleSchedule: Schedule = (run) => {
  const idle = (
    globalThis as {
      requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number;
    }
  ).requestIdleCallback;
  if (typeof idle === "function") idle(run, { timeout: 1000 });
  else setTimeout(run, 50);
};

/** collectChatFiles in slices of at most `sliceMs` (one message can overrun), off the render path. Returns a cancel. */
export function scheduleChatFiles(
  messages: readonly MessageLike[],
  folders: readonly ChatFolder[],
  done: (files: ChatFile[]) => void,
  {
    sliceMs = 8,
    schedule = idleSchedule,
  }: { sliceMs?: number; schedule?: Schedule } = {},
): () => void {
  let cancelled = false;
  let next = 0;
  const step = () => {
    if (cancelled) return;
    const end = performance.now() + sliceMs;
    do {
      const message = messages[next];
      if (message && message.role === "assistant") collectMessageFiles(message);
      next += 1;
    } while (next < messages.length && performance.now() < end);
    if (next < messages.length) schedule(step);
    else done(collectChatFiles(messages, folders));
  };
  schedule(step);
  return () => {
    cancelled = true;
  };
}
