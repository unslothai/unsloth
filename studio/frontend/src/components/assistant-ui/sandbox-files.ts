// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type SandboxFile = {
  name: string;
  size: number | null;
  modified?: number;
  /** present_file only: the model's display name for the handover card. */
  title?: string;
};

export type TablePreview = {
  shape: [rows: number, columns: number];
  index: string[];
  columns: string[];
  dtypes: string[];
  rows: string[][];
};

export function pythonOutputForCopy(text: string, table: TablePreview | undefined, asText: boolean): string {
  if (!table?.rows.length || asText) return text;
  // Pandas' text summary can contain different rows than the rendered preview.
  const cell = (value: string) => /["\t\r\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value;
  return [[...table.index, ...table.columns], ...table.rows]
    .map((row) => row.map(cell).join("\t"))
    .join("\n");
}

const TABLE_LINE = /\n__TABLE__:([^\n]*)(?=\n__|$)/;
const FILES_MARKER = "\n__FILES__:";
const FOLDER_MARKER = /\n__FOLDER__:(\d+)(?=\n__FILES__:|\n__IMAGES__:|$)/;

export const SANDBOX_RUN_TOOLS = new Set(["python", "terminal"]);

export function editedSandboxReceiptPath(toolName: unknown, text: unknown): string | undefined {
  if (toolName !== "edit_file" || typeof text !== "string") return undefined;
  return /^Edited ([^\r\n]+) \([1-9]\d* replacements?\)(?:\n|$)/.exec(text)?.[1];
}

/** Keep in sync with MEDIA_CHAT_TOOLS in studio/backend/core/inference/media_chat_tools.py. */
export const MEDIA_CHAT_TOOLS: ReadonlySet<string> = new Set([
  "generate_image",
  "edit_picture",
  "generate_video",
]);

export const PICTURE_CHAT_TOOLS: ReadonlySet<string> = new Set(["generate_image", "edit_picture"]);

/** The tools that emit the file envelope; edit_file for a file it created, present_file for each
 *  file it hands over, and the media tools for the file they rendered. Nothing else's output is an envelope. */
export const SANDBOX_FILE_TOOLS = new Set([
  ...SANDBOX_RUN_TOOLS,
  "edit_file",
  "present_file",
  ...MEDIA_CHAT_TOOLS,
]);

/** Other tools' __IMAGES__ lines are model content the card keeps. */
export const IMAGE_SENTINEL_TOOLS = new Set([
  ...SANDBOX_RUN_TOOLS,
  "code_execution",
  ...PICTURE_CHAT_TOOLS,
]);

function isSandboxFile(entry: unknown): entry is SandboxFile {
  if (typeof entry !== "object" || entry === null) return false;
  const { name, size, title } = entry as { name?: unknown; size?: unknown; title?: unknown };
  return (
    typeof name === "string" &&
    name.length > 0 &&
    (size === null || size === undefined || typeof size === "number") &&
    // An optional title must still be a string; persisted content can carry anything.
    (title === undefined || typeof title === "string")
  );
}

export function isTablePreview(value: unknown): value is TablePreview {
  if (typeof value !== "object" || value === null) return false;
  const { shape, index, columns, dtypes, rows } = value as Record<string, unknown>;
  const strings = (list: unknown): list is string[] =>
    Array.isArray(list) && list.every((item) => typeof item === "string");
  return (
    Array.isArray(shape) &&
    shape.length === 2 &&
    shape.every((count) => Number.isSafeInteger(count) && count >= 0) &&
    strings(index) &&
    index.length <= 50 &&
    strings(columns) &&
    strings(dtypes) &&
    dtypes.length === columns.length &&
    columns.length <= Math.min(shape[1], 50) &&
    Array.isArray(rows) &&
    rows.length <= Math.min(shape[0], 60) &&
    rows.every((row) => strings(row) && row.length === index.length + columns.length)
  );
}

/** `__FILES__` precedes `__IMAGES__`: older clients slice from that marker on. */
export function extractCreatedFiles(raw: string): {
  text: string;
  files: SandboxFile[];
  folder?: number;
  table?: TablePreview;
} {
  const drawn = TABLE_LINE.exec(raw);
  if (drawn) {
    try {
      const table: unknown = JSON.parse(drawn[1]);
      const rest = raw.slice(0, drawn.index) + raw.slice(drawn.index + drawn[0].length);
      if (isTablePreview(table)) return { ...extractCreatedFiles(rest), table };
    } catch {
      // Keep a malformed line as text.
    }
  }
  const ran = FOLDER_MARKER.exec(raw);
  if (ran) return { ...extractCreatedFiles(raw.replace(ran[0], "")), folder: Number(ran[1]) };
  const start = raw.lastIndexOf(FILES_MARKER);
  if (start === -1) return { text: raw, files: [] };

  const payloadStart = start + FILES_MARKER.length;
  const nextMarker = raw.indexOf("\n__", payloadStart);
  const end = nextMarker === -1 ? raw.length : nextMarker;
  try {
    const parsed: unknown = JSON.parse(raw.slice(payloadStart, end));
    if (!Array.isArray(parsed) || !parsed.every(isSandboxFile)) {
      return { text: raw, files: [] };
    }
    return { text: raw.slice(0, start) + raw.slice(end), files: parsed };
  } catch {
    return { text: raw, files: [] };
  }
}

export function isSandboxFileList(val: unknown): boolean {
  if (val === undefined || val === null) return true;
  if (!Array.isArray(val)) return false;
  return val.every(
    (entry) =>
      typeof entry === "object" &&
      entry !== null &&
      typeof (entry as { name?: unknown }).name === "string",
  );
}

type RanIn = { sessionId: string; folder?: number };

export function folderSession({ sessionId, folder = 0 }: RanIn): string {
  return sessionId.startsWith("project-") ? `${sessionId}@${folder}` : sessionId;
}

/** Both sides of a Compare in a project write to one folder: this names the files as one side left them. */
export function sideSession(sessionId: string, threadId: string): string {
  return sessionId.startsWith("project-") ? `${sessionId}\u0000${threadId}` : sessionId;
}

export function isLaterVersion(response: Response): boolean {
  return response.headers.has("X-Unsloth-File-Changed");
}

export function splitSideSession(session: string): { sessionId: string; chat?: string } {
  const [sessionId, chat] = session.split("\u0000");
  return { sessionId, chat };
}

export function isSandboxToolResult(
  val: unknown,
): val is RanIn & { text: string } {
  if (typeof val !== "object" || val === null) return false;
  const v = val as {
    text?: unknown;
    sessionId?: unknown;
    images?: unknown;
    files?: unknown;
  };
  return (
    typeof v.text === "string" &&
    typeof v.sessionId === "string" &&
    Array.isArray(v.images) &&
    isSandboxFileList(v.files)
  );
}

/** The browser-tab key for a sandbox file, shared by the chip row and the handover cards so both
 *  open the same tab for the same file. */
export function sandboxFileOpenKey(sessionId: string, file: string): string {
  return `sandbox:${sessionId}:${file}`;
}

export function hasCreatedFiles(toolName: unknown, result: unknown): boolean {
  if (typeof toolName !== "string" || !SANDBOX_FILE_TOOLS.has(toolName)) return false;
  if (!isSandboxToolResult(result)) return false;
  const { files } = result as { files?: unknown[] | null };
  return Array.isArray(files) && files.length > 0;
}

function withoutMoveNumber(name: string): string {
  return name.replace(/ \((?:[2-9]|[1-9]\d{1,2})\)(?=(?:\.[^./]*)?$)/, "");
}

export function withRowAfterMove<T extends RanIn & { text: string; files: SandboxFile[] }>(
  toolName: unknown,
  result: T,
  messages: readonly { content: unknown }[],
  unmarkedFolder?: (sessionId: string) => number | undefined,
): T {
  const receipt = editedSandboxReceiptPath(toolName, result.text);
  if (!receipt?.startsWith("./")) return result;
  const name = receipt.slice(2);
  const folderOf = ({ sessionId, folder = unmarkedFolder?.(sessionId) }: RanIn) => folderSession({ sessionId, folder });
  const here = folderOf(result);
  let last = here;
  const original = withoutMoveNumber(name);
  let sawOriginal = false;
  const parts = messages.flatMap(({ content }) => (Array.isArray(content) ? content : []));
  for (const part of parts as ({ toolName?: unknown; result?: unknown } | null)[]) {
    if (!part || !hasCreatedFiles(part.toolName, part.result)) continue;
    const row = part.result as T;
    const at = folderOf(row);
    for (const file of row.files) {
      if (file.name === original) sawOriginal = true;
      if (file.name === name) last = at;
      else if (at !== here) {
        const source = withoutMoveNumber(file.name);
        if (file.name === original || source === name || (sawOriginal && source === original)) last = at;
      }
    }
  }
  return last === here ? result : { ...result, files: [{ name, size: null }] };
}

/** ASGI decodes %2F before it matches a route. */
const PATH_SAFE_SESSION = /^[A-Za-z0-9_-]{1,64}(?:@\d+)?$/;

export const SANDBOX_ROUTE_PREFIX = "/api/inference/sandbox/";

export function sandboxRoutePrefix(sessionId: string): {
  prefix: string;
  query: string;
} {
  const { sessionId: folder, chat } = splitSideSession(sessionId);
  if (chat) {
    const { prefix, query } = sandboxRoutePrefix(folder);
    return { prefix, query: `${query ? `${query}&` : "?"}chat=${encodeURIComponent(chat)}` };
  }
  if (PATH_SAFE_SESSION.test(sessionId)) {
    return {
      prefix: `${SANDBOX_ROUTE_PREFIX}${encodeURIComponent(sessionId)}`,
      query: "",
    };
  }
  return {
    prefix: "/api/inference/sandbox/_",
    query: `?session=${encodeURIComponent(sessionId)}`,
  };
}

type SandboxRuns = { first?: RanIn; before: (RanIn | undefined)[] };
const sandboxRuns = new WeakMap<readonly unknown[], SandboxRuns>();

/** The first sandbox result, and the last one before each part. Every text block asks on each streamed update. */
function sandboxRunsOf(parts: readonly unknown[]): SandboxRuns {
  let runs = sandboxRuns.get(parts);
  if (runs === undefined) {
    let last: RanIn | undefined;
    const before: (RanIn | undefined)[] = [undefined];
    runs = { before };
    for (const { toolName, result } of parts as readonly { toolName?: unknown; result?: unknown }[]) {
      if (typeof toolName === "string" && SANDBOX_FILE_TOOLS.has(toolName) && isSandboxToolResult(result)) {
        last = result;
        runs.first ??= last;
      }
      before.push(last);
    }
    sandboxRuns.set(parts, runs);
  }
  return runs;
}

export function replySandboxSession(
  message: { metadata?: { custom?: Record<string, unknown> }; parts: readonly unknown[] },
  partIndex = message.parts.length,
): string | undefined {
  const details = message.metadata?.custom?.responseDetails as
    | { sessionId?: unknown; folder?: number }
    | undefined;
  const { first, before: ran } = sandboxRunsOf(message.parts);
  const sessionId = typeof details?.sessionId === "string" ? details.sessionId : first?.sessionId;
  if (sessionId === undefined) return undefined;
  const before = ran[Math.min(partIndex, message.parts.length)];
  const folder = before ? (before.folder ?? details?.folder) : (details?.folder ?? first?.folder);
  return folderSession({ sessionId, folder });
}

export function sandboxSessionIdFor(
  threadId: string | undefined,
  projectId: string | null | undefined,
): string | undefined {
  return projectId ? `project-${projectId}` : threadId;
}

/** Mirrors _SANDBOX_MEDIA_TYPES in backend/routes/inference.py; no .svg: it could run script. */
export const SANDBOX_INLINE_IMAGE_EXTS = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".gif",
  ".webp",
  ".bmp",
  ".avif",
]);

export const SANDBOX_INLINE_VIDEO_EXTS = new Set([".mp4", ".webm", ".mov", ".m4v"]);

const HAS_SCHEME_RE = /^[a-zA-Z][a-zA-Z0-9+\-.]*:/;
const PROTOCOL_RELATIVE_RE = /^[/\\]{2}/;

export function decodeSegment(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

export function sandboxFileForSrc(src: string): string | null {
  return sandboxFileWithExt(src, SANDBOX_INLINE_IMAGE_EXTS);
}

export function sandboxVideoFileForSrc(src: string): string | null {
  return sandboxFileWithExt(src, SANDBOX_INLINE_VIDEO_EXTS);
}

function sandboxFileWithExt(src: string, exts: ReadonlySet<string>): string | null {
  const file = sandboxPathForSrc(src);
  if (file === null) return null;
  const name = file.slice(file.lastIndexOf("/") + 1);
  return exts.has(name.slice(name.lastIndexOf(".")).toLowerCase()) ? file : null;
}

const LINK_FILE_EXTS = new Set(
  ("csv tsv json jsonl txt md markdown html htm pdf png jpg jpeg gif webp svg bmp py ipynb js ts sh " +
    "yaml yml toml xml log xlsx xls docx doc pptx odt ods zip tar gz parquet wav mp3 mp4 m4v webm mov").split(" "),
);
const HOST_SEGMENT_RE = /^(?:(?:[\p{L}\p{N}-]+\.)+(?:\p{L}{2,}|xn--[a-z\d-]+)|\d{1,3}(?:\.\d{1,3}){3})(?::\d+)?$/iu;

export function sandboxFileForHref(href: string): string | null {
  const trimmed = href.trim();
  if (trimmed.startsWith("#") || /^www\./i.test(trimmed)) return null;
  const file = sandboxPathForSrc(href);
  const ext = file && /[^/]\.([A-Za-z0-9]{1,8})$/.exec(file)?.[1]?.toLowerCase();
  if (!file || !ext) return null;
  const [first, ...rest] = file.split("/");
  if (rest.length === 0) return LINK_FILE_EXTS.has(ext) ? file : null;
  return HOST_SEGMENT_RE.test(first ?? "") ? null : file;
}

function sandboxPathForSrc(src: string): string | null {
  const trimmed = src.trim();
  if (!trimmed || HAS_SCHEME_RE.test(trimmed) || PROTOCOL_RELATIVE_RE.test(trimmed)) {
    return null;
  }
  const path = trimmed.split("?")[0].split("#")[0];
  if (path.startsWith("/") && !path.startsWith(SANDBOX_ROUTE_PREFIX)) {
    return null;
  }
  const segments = path.startsWith(SANDBOX_ROUTE_PREFIX)
    ?
      path.slice(SANDBOX_ROUTE_PREFIX.length).split("/").slice(1)
    : path.split("/");
  // Decode before judging: %2e%2e is "..".
  const decoded = segments.map(decodeSegment);
  // Encoded separators must not become new path segments.
  if (decoded.some((segment) => segment === ".." || /[/\\]/.test(segment))) {
    return null;
  }
  const parts = decoded.filter((segment) => segment !== ".");
  return parts.length > 0 ? parts.join("/") : null;
}

export function sandboxSessionInSrc(src: string): string | null {
  const trimmed = src.trim();
  if (!trimmed || HAS_SCHEME_RE.test(trimmed) || PROTOCOL_RELATIVE_RE.test(trimmed)) {
    return null;
  }
  const [path, ...query] = trimmed.split("#")[0].split("?");
  if (!path.startsWith(SANDBOX_ROUTE_PREFIX)) return null;
  const segment = path.slice(SANDBOX_ROUTE_PREFIX.length).split("/")[0] ?? "";
  const params = new URLSearchParams(query.join("?"));
  const session = params.get("session") || (segment ? decodeSegment(segment) : null);
  const chat = params.get("chat");
  return session && chat ? sideSession(session, chat) : session;
}

export function markdownSandboxImageSrc(
  src: string,
  ctx: { threadId: string | undefined; projectId: string | null | undefined },
): string | null {
  return sandboxRouteFor(src, sandboxFileForSrc(src), ctx);
}

export function markdownSandboxVideoSrc(src: string, ctx: SandboxScope): string | null {
  return sandboxRouteFor(src, sandboxVideoFileForSrc(src), ctx);
}

type SandboxScope = { threadId: string | undefined; projectId: string | null | undefined };

function sessionForSrc(src: string, ctx: SandboxScope): string | undefined {
  const scope = sandboxSessionIdFor(ctx.threadId, ctx.projectId);
  const named = sandboxSessionInSrc(src);
  if (named === null || ["@", "\u0000"].some((next) => scope?.startsWith(named + next))) return scope;
  const { chat } = splitSideSession(scope ?? "");
  return chat && !splitSideSession(named).chat ? sideSession(named, chat) : named;
}

function sandboxRouteFor(src: string, file: string | null, ctx: SandboxScope): string | null {
  if (file === null) return null;
  const sessionId = sessionForSrc(src, ctx);
  return sessionId ? sandboxFilePath(sessionId, file) : null;
}

export function sandboxFilePath(sessionId: string, filename: string): string {
  const path = filename
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/");
  const { prefix, query } = sandboxRoutePrefix(sessionId);
  return `${prefix}/${path}${query}`;
}

export function markdownSandboxLinkHref(
  href: string,
  ctx: { threadId: string | undefined; projectId: string | null | undefined },
): string | null {
  const file = sandboxFileForHref(href);
  if (file === null) return null;
  const sessionId = sessionForSrc(href, ctx);
  return sessionId ? sandboxFilePath(sessionId, file) : null;
}
