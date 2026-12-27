// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Code, FootnoteReference, Nodes } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { mathFromMarkdown } from "mdast-util-math";
import { gfm } from "micromark-extension-gfm";
import { math } from "micromark-extension-math";
import { getCodeFilename } from "../../../components/assistant-ui/code-filename.ts";
import type { ChatOutputLocation } from "../../../components/assistant-ui/chat-output-target.ts";
import {
  IMAGE_SENTINEL_TOOLS,
  SANDBOX_FILE_TOOLS,
  type SandboxFile,
  editedSandboxReceiptPath,
  isSandboxToolResult,
} from "../../../components/assistant-ui/sandbox-files.ts";
import { normalizeEscapedInlineMath } from "../../../lib/escaped-inline-math.ts";
import { preprocessLaTeX } from "../../../lib/latex.ts";
import {
  foldSearchText,
  matchesSearch,
  searchTerms,
} from "../../../lib/search-match.ts";
import {
  fenceLanguage,
  isRenderableRenderHtmlToolPart,
  type LiveFence,
  liveFence,
} from "../artifacts/html-fences.ts";
import { getArtifactFilename } from "../artifacts/types.ts";
import { closeLiveBlocks } from "../live/live-closing.ts";
import { cutOffLiveSource, liveFenceOf, liveSource } from "../live/live-fences.ts";
import { liveMarkOf } from "../live/live-replies.ts";
import { type LiveNames, liveTitle, pageFileName } from "../live/live-text.ts";
import { endedEarlyInPart } from "../utils/continuation.ts";
import { userPromptText } from "../utils/rewind.ts";

export type ChatFileKind = "code" | "html" | "image" | "file";

type FilePrompt = { id: string; text: string };

type FileLocation =
  | { partIndex: number; blockIndex: number; blockCount: number }
  | ChatOutputLocation;

export type ChatFile = {
  id: string;
  name: string;
  kind: ChatFileKind;
  /** null: in the chat folder, but no message names it (uploaded, or written by a tool that did not list it). */
  messageId: string | null;
  location?: FileLocation;
  prompt: FilePrompt | null;
  text?: string;
  live?: LiveFence & { cutOff: boolean };
  dataUrl?: string;
  sizeBytes?: number;
  sandbox?: { sessionId: string; name: string };
  edits?: string[];
};

/** The chat folder listing (`GET /api/inference/sandbox/{id}`). */
export type ChatFolder = { sessionId: string; files: readonly SandboxFile[] };

export function filesNamedElsewhere(files: readonly ChatFile[], listed: readonly string[]): string[] {
  return files.flatMap(({ sandbox }) =>
    sandbox && !listed.includes(sandbox.sessionId) ? [`${sandbox.sessionId}\0${sandbox.name}`] : [],
  );
}

/** An unchanged copy a move made is listed once. Folders in `left` show only the files in `named`. */
export function withoutMovedCopies(
  current: ChatFolder,
  earlier: readonly ChatFolder[],
  left: readonly ChatFolder[] = [],
  named: readonly string[] = [],
): ChatFolder {
  const key = ({ name, size, modified }: SandboxFile) => `${name}\0${size}\0${modified}`;
  const shown = new Set(named);
  const originals = new Set([
    ...earlier.flatMap(({ files }) => files.map(key)),
    ...left.flatMap(({ sessionId, files }) =>
      files.filter(({ name }) => shown.has(`${sessionId}\0${name}`)).map(key),
    ),
  ]);
  return { ...current, files: current.files.filter((file) => !originals.has(key(file))) };
}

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
  status?: { type: string };
  metadata?: unknown;
};

export type LiveListing = { names: LiveNames; pages: boolean };

const IMAGE_EXT = /\.(png|jpe?g|gif|webp|bmp|avif|svg)$/i;
const EXTENSION_QUERY = /^\.[\w-]+(?:\.[\w-]+)*$/;
// Cheap gate before parsing: a fence opener or an indented code line.
const MAY_HOLD_CODE_RE = /```|~~~|^(?: {4}|\t)/m;
const SNIPPET_MARKDOWN_OPTIONS = {
  extensions: [gfm(), math({ singleDollarTextMath: true })],
  mdastExtensions: [gfmFromMarkdown(), mathFromMarkdown()],
};

type CodeBlock = { language: string | null; source: string; meta?: string };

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
    (sum, block) =>
      sum + block.source.length + (block.language?.length ?? 0) + (block.meta?.length ?? 0),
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

/** Nonempty snippets in the order their code blocks appear in the chat. */
export function extractCodeFences(markdown: string): CodeBlock[] {
  if (!MAY_HOLD_CODE_RE.test(markdown)) {
    return [];
  }
  return cachedCodeFences(markdown).map((block) => ({ ...block }));
}

function parseCodeFences(markdown: string): CodeBlock[] {
  const tree = fromMarkdown(
    preprocessLaTeX(normalizeEscapedInlineMath(closeLiveBlocks(markdown))),
    SNIPPET_MARKDOWN_OPTIONS,
  );
  type Section = (Code | FootnoteReference)[];
  const body: Section = [];
  const footnotes = new Map<string, Section>();
  const visit = (node: Nodes, section: Section) => {
    if (node.type === "code" || node.type === "footnoteReference") {
      section.push(node);
    } else if ("children" in node) {
      if (node.type === "footnoteDefinition") {
        section = [];
        if (!footnotes.has(node.identifier)) {
          footnotes.set(node.identifier, section);
        }
      }
      for (const child of node.children) visit(child, section);
    }
  };
  visit(tree, body);

  // GFM renders each referenced footnote once at the end, in first-reference order.
  const blocks: CodeBlock[] = [];
  const sections = new Set([body]);
  for (const section of sections) {
    for (const node of section) {
      if (node.type === "footnoteReference") {
        const note = footnotes.get(node.identifier);
        if (note) sections.add(note);
      } else if (node.value.trim()) {
        const meta = node.meta && liveFenceOf(node, true) ? { meta: node.meta } : {};
        blocks.push({ language: node.lang ?? null, source: node.value, ...meta });
      }
    }
  }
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

type Found = Omit<ChatFile, "prompt" | "edits"> & { diff?: string };

type EditReceipt = {
  editPath: string;
  sessionId?: string;
  messageId: string;
  location: ChatOutputLocation;
  diff?: string;
};

function receiptDiff(text: unknown): string | undefined {
  if (typeof text !== "string") return undefined;
  const receipt = text.split("\n\n", 1)[0] ?? "";
  const body = receipt.slice(receipt.indexOf("\n") + 1);
  return receipt.includes("\n") && body.trim() ? body : undefined;
}

const messageCache = new WeakMap<object, { files: (Found | EditReceipt)[]; listing: string }>();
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

function folderFile(
  sessionId: string,
  name: string,
  messageId: string | null = null,
  location?: ChatOutputLocation,
): Found {
  return sandboxFound(`folder:${sessionId}:${name}`, messageId, sessionId, name, location);
}

function editedFilePath(receipt: string, args: unknown): string | null {
  const canonical = receipt.startsWith("./");
  const path = canonical
    ? receipt.slice(2)
    : (args as { path?: unknown } | null)?.path;
  if (typeof path !== "string") return null;
  const raw = canonical ? path : path.trim();
  if (raw.startsWith("/") || /[\\\r\n]/.test(raw) || (!canonical && /^[A-Za-z]:/.test(raw))) {
    return null;
  }
  const parts = raw.split("/").filter((part) => part !== "" && part !== ".");
  if (!parts.length || parts.includes("..") || (!canonical && parts.at(-1) !== receipt)) {
    return null;
  }
  return parts.join("/");
}

/** All tools in an assistant turn run in the same workspace. An imported mixed turn is ambiguous. */
function sessionFromTurn(message: MessageLike): string | null | undefined {
  let session: string | undefined;
  for (const raw of message.content) {
    const part = raw as PartLike;
    if (part.type !== "tool-call" || !SANDBOX_FILE_TOOLS.has(part.toolName ?? "") ||
        !isSandboxToolResult(part.result)) continue;
    if (session !== undefined && session !== part.result.sessionId) return null;
    session = part.result.sessionId;
  }
  return session;
}

function textPartFiles(
  message: MessageLike,
  partIndex: number,
  text: string,
  live: LiveListing | undefined,
): Found[] {
  const blocks = extractCodeFences(text);
  const reply = { ...message, parts: message.content as { type: string }[] };
  const cutOff = live && endedEarlyInPart(reply, partIndex) ? cutOffLiveSource(text, live.pages) : null;
  return blocks.flatMap((block, blockIndex): Found[] => {
    const file = {
      id: `${message.id}:${partIndex}:${blockIndex}`,
      messageId: message.id,
      location: { partIndex, blockIndex, blockCount: blocks.length },
      text: block.source,
    };
    const firstLine = [block.language, block.meta].filter(Boolean).join(" ");
    const fence = live ? liveFence(firstLine, block.source, live.pages) : null;
    if (live && fence) {
      const page = fence.kind === "page";
      if (page && pageFileName(fence.source)) return [];
      return [
        {
          ...file,
          name: getArtifactFilename({ title: liveTitle(fence, live.names) }, page ? "html" : "svg"),
          kind: page ? "html" : "image",
          live: { ...fence, cutOff: cutOff === liveSource(fence.source) },
        },
      ];
    }
    const language = fenceLanguage(block.language ?? "");
    const isHtml = language.toLowerCase() === "html";
    return [
      {
        ...file,
        name: isHtml ? "snippet.html" : getCodeFilename(language),
        kind: isHtml ? "html" : "code",
      },
    ];
  });
}

function collectMessageFiles(message: MessageLike, listing?: LiveListing): (Found | EditReceipt)[] {
  const live = listing && liveMarkOf(message.metadata) ? listing : undefined;
  const key = live ? [live.names.drawing, live.names.page, live.pages].join("\0") : "";
  const cached = messageCache.get(message);
  if (cached?.listing === key) return cached.files;
  const found: (Found | EditReceipt)[] = [];
  message.content.forEach((raw, partIndex) => {
    const part = raw as PartLike;
    const base = `${message.id}:${partIndex}`;
    if (part.type === "text" && typeof part.text === "string") {
      found.push(...textPartFiles(message, partIndex, part.text, live));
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
    if (toolName === "edit_file") {
      const wrapped = isSandboxToolResult(result) ? result : null;
      const receipt = editedSandboxReceiptPath(toolName, wrapped?.text ?? result);
      if (receipt) {
        const path = editedFilePath(receipt, part.args);
        if (!path) return;
        const edit = { ...location, edited: true };
        const diff = receiptDiff(wrapped?.text ?? result);
        if (receipt.startsWith("./") && wrapped?.sessionId) {
          found.push({ ...folderFile(wrapped.sessionId, path, message.id, edit), diff });
        } else {
          found.push({ editPath: path, sessionId: wrapped?.sessionId, messageId: message.id, location: edit, diff });
        }
        return;
      }
    }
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
  messageCache.set(message, { files: found, listing: key });
  return found;
}

function sessionsByFilePath(
  messages: readonly MessageLike[],
  folders: readonly ChatFolder[],
  live: LiveListing | undefined,
) {
  const paths = new Map<string, Set<string>>();
  function remember(path: string, session: string) {
    const sessions = paths.get(path);
    if (sessions) sessions.add(session);
    else paths.set(path, new Set([session]));
  }
  for (const folder of folders) {
    for (const file of folder.files) remember(file.name, folder.sessionId);
  }
  for (const message of messages) {
    if (message.role !== "assistant") continue;
    for (const file of collectMessageFiles(message, live)) {
      if ("sandbox" in file && file.sandbox) remember(file.sandbox.name, file.sandbox.sessionId);
    }
  }
  return paths;
}

/**
 * Name files at first sight, but show a repeated sandbox path under the latest
 * prompt that referenced it. Folder scans cannot establish which prompt wrote a file.
 */
export function collectChatFiles(
  messages: readonly MessageLike[],
  folders: readonly ChatFolder[] = [],
  live?: LiveListing,
): ChatFile[] {
  const files = new Map<string, ChatFile>();
  const used = new Set<string>();
  const next = new Map<string, number>();
  const add = (file: Found, prompt: FilePrompt | null) => {
    const key = file.sandbox
      ? `sandbox:${file.sandbox.sessionId}\u0000${file.sandbox.name}`
      : `message:${file.id}`;
    const previous = files.get(key);
    if (previous && file.messageId === null) {
      if (!previous.name) previous.name = uniqueName(file.name, used, next);
      return previous;
    }
    // Keep the first position within a prompt, but point to the latest tool call.
    if (previous && previous.prompt?.id !== prompt?.id) {
      files.delete(key);
    }
    const { diff, ...rest } = file;
    const edits = diff ? [...(previous?.edits ?? []), diff] : previous?.edits;
    const collected: ChatFile = {
      ...rest,
      ...(edits ? { edits } : {}),
      id: previous?.id ?? file.id,
      // If the file came from the folder, assign its display name in folder order as usual.
      name: previous?.name || (
        file.location && "edited" in file.location ? "" : uniqueName(file.name, used, next)
      ),
      prompt,
    };
    files.set(key, collected);
    return collected;
  };
  let editPaths: Map<string, Set<string>> | undefined;
  let user: MessageLike | null = null;
  for (const message of messages) {
    if (message.role === "user") {
      user = message;
    } else if (message.role === "assistant") {
      const found = collectMessageFiles(message, live);
      if (found.length) {
        const prompt = user ? filePrompt(user) : null;
        const turnSession = found.some((file) => "editPath" in file && !file.sessionId)
          ? sessionFromTurn(message)
          : undefined;
        for (const file of found) {
          if ("editPath" in file) {
            editPaths ??= sessionsByFilePath(messages, folders, live);
            const sessions = editPaths.get(file.editPath);
            // Older receipts did not record a session. Never guess between two folders.
            const recorded = file.sessionId ?? turnSession;
            const session = recorded === undefined && sessions?.size === 1
              ? sessions.values().next().value
              : recorded;
            if (session && sessions?.has(session)) {
              add(
                {
                  ...folderFile(session, file.editPath, file.messageId, file.location),
                  diff: file.diff,
                },
                prompt,
              );
            }
          } else {
            add(file, prompt);
          }
        }
      }
    }
  }
  for (const folder of folders) {
    for (const { name, size } of folder.files) {
      const file = add(folderFile(folder.sessionId, name), null);
      if (size !== null) {
        file.sizeBytes = size;
      }
    }
  }
  return Array.from(files.values(), (file) => {
    if (!file.name && file.sandbox) {
      file.name = uniqueName(baseName(file.sandbox.name), used, next);
    }
    return file;
  });
}

export type ChatFileGroup = {
  promptId: string | null;
  promptText: string;
  files: ChatFile[];
  flat?: boolean;
};

export type ChatFileSort = "newest" | "oldest" | "name" | "size";

function utf8Bytes(text: string): number {
  let bytes = text.length;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code >= 0x80) {
      bytes += code >= 0x800 && (code < 0xd800 || code > 0xdfff) ? 2 : 1;
    }
  }
  return bytes;
}

export function chatFileBytes(file: ChatFile): number | null {
  return file.sizeBytes ?? (file.text != null ? utf8Bytes(file.text) : null);
}

const NAME_ORDER = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

export function arrangeChatFiles(
  files: readonly ChatFile[],
  query: string,
  sort: ChatFileSort,
  keep: (file: ChatFile) => boolean = () => true,
): ChatFileGroup[] {
  const kept = files.filter(keep);
  if (sort === "newest" || sort === "oldest") {
    return groupChatFiles(kept, query, sort === "newest");
  }
  const matched = groupChatFiles(kept, query, true).flatMap((group) => group.files);
  matched.sort((a, b) =>
    sort === "name"
      ? NAME_ORDER.compare(a.name, b.name)
      : (chatFileBytes(b) ?? -1) - (chatFileBytes(a) ?? -1) ||
        NAME_ORDER.compare(a.name, b.name),
  );
  return matched.length ? [{ promptId: null, promptText: "", files: matched, flat: true }] : [];
}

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
    live,
    sliceMs = 8,
    schedule = idleSchedule,
  }: { live?: LiveListing; sliceMs?: number; schedule?: Schedule } = {},
): () => void {
  let cancelled = false;
  let next = 0;
  const step = () => {
    if (cancelled) return;
    const end = performance.now() + sliceMs;
    do {
      const message = messages[next];
      if (message && message.role === "assistant") collectMessageFiles(message, live);
      next += 1;
    } while (next < messages.length && performance.now() < end);
    if (next < messages.length) schedule(step);
    else done(collectChatFiles(messages, folders, live));
  };
  schedule(step);
  return () => {
    cancelled = true;
  };
}
