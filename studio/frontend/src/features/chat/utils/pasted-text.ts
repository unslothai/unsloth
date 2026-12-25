// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  clipboardAdvertisesFiles,
  clipboardHasFileEntries,
} from "./clipboard-payload.ts";

const PASTED_TEXT_MIME = "text/plain";
// 0 keeps every paste inline.
export const PASTED_TEXT_THRESHOLD_OFF = 0;
export const PASTED_TEXT_DEFAULT_MIN_CHARS = 4000;
export const PASTED_TEXT_THRESHOLD_CHOICES = [
  PASTED_TEXT_THRESHOLD_OFF,
  2000,
  PASTED_TEXT_DEFAULT_MIN_CHARS,
  8000,
  16000,
] as const;
const PASTED_TEXT_NAME_MAX_CHARS = 32;
const PASTED_TEXT_NAME_SCAN_CHARS = 256;
const PASTED_TEXT_NAME_TOTAL_SCAN_CHARS = 64 * 1024;
const PASTED_TEXT_FALLBACK_NAME = "Pasted text";
const PASTED_TEXT_TAG = "pasted_text";
const ATTACHMENT_SAMPLE_CHARS = 512;
const UNSAFE_NAME_CHARS = /[\\/:*?"<>|\p{Cc}]/gu;

type ClipboardTextPasteEvent = {
  readonly clipboardData: DataTransfer | null;
  readonly defaultPrevented: boolean;
  preventDefault: () => void;
};

type PlainPasteKeyEvent = {
  readonly code?: string;
  readonly key?: string;
  readonly keyCode?: number;
  readonly metaKey: boolean;
  readonly ctrlKey: boolean;
  readonly shiftKey: boolean;
  readonly altKey: boolean;
};

/** Follows the physical key, not the layout or Option-produced character. */
const V_KEY_CODE = 86;

let macPlatform: boolean | null = null;

function isMacPlatform(): boolean {
  if (macPlatform !== null) return macPlatform;
  if (typeof navigator === "undefined") return false;
  macPlatform = /mac|iphone|ipad|ipod/i.test(
    `${navigator.platform ?? ""} ${navigator.userAgent ?? ""}`,
  );
  return macPlatform;
}

/** Opt-Shift-Cmd-V on macOS (its Edit menu chord), Ctrl+Shift+V elsewhere. */
export function isPlainPasteChord(
  event: PlainPasteKeyEvent,
  mac: boolean = isMacPlatform(),
): boolean {
  if (!event.shiftKey) return false;
  if (mac ? !event.metaKey || event.ctrlKey : !event.ctrlKey || event.metaKey) {
    return false;
  }
  if (event.altKey && !mac) return false;
  // The layout decides: a key that types a letter answers for itself (e.g. Dvorak).
  const typed = (event.key ?? "").toLowerCase();
  if (!event.altKey && typed.length === 1 && typed >= "a" && typed <= "z") {
    return typed === "v";
  }
  // No letter (Option rewrote it): either `code` or `keyCode` saying V is enough.
  return event.code === "KeyV" || event.keyCode === V_KEY_CODE;
}

/** Must expire: on macOS Shift-Cmd-V may paste nothing, and the next paste has no keydown. */
export const PLAIN_PASTE_GESTURE_MS = 1000;

export function plainPasteStillCounts(chordAt: number, now: number): boolean {
  return chordAt > 0 && now - chordAt < PLAIN_PASTE_GESTURE_MS;
}

// Identity marks a pasted blob; a sent message keeps no File, so the wrapper carries it.
const pastedTextFiles = new WeakSet<File>();
const pastedTextByFile = new WeakMap<File, string>();

export function shouldAttachPastedText(
  text: string,
  minChars: number = PASTED_TEXT_DEFAULT_MIN_CHARS,
): boolean {
  if (text.length === 0) return false;
  if (minChars <= PASTED_TEXT_THRESHOLD_OFF) return false;
  return text.length >= minChars;
}

const NAMES_SOMETHING = /[\p{L}\p{N}]/u;
const FENCE_LINE = /^\s*(?:```|~~~)/;
const LINE_MARKER = /^\s*(?:#{1,6}|>|[-*+])\s+/;

function firstTextLine(text: string): string {
  const limit = Math.min(text.length, PASTED_TEXT_NAME_TOTAL_SCAN_CHARS);
  let start = 0;
  while (start < limit) {
    const end = text.indexOf("\n", start);
    const stop = Math.min(
      end === -1 ? text.length : end,
      start + PASTED_TEXT_NAME_SCAN_CHARS,
    );
    const line = text.slice(start, stop);
    if (NAMES_SOMETHING.test(line) && !FENCE_LINE.test(line)) {
      return line.replace(LINE_MARKER, "");
    }
    if (end === -1) return "";
    start = end + 1;
  }
  return "";
}

export function pastedTextTitle(text: string): string {
  return firstTextLine(text).replace(/[\s\p{Cc}]+/gu, " ").trim();
}

export function pastedTextFileName(text: string): string {
  const cleaned = firstTextLine(text)
    .replace(UNSAFE_NAME_CHARS, " ")
    .replace(/\s+/g, " ")
    .trim();

  let snippet = cleaned.slice(0, PASTED_TEXT_NAME_MAX_CHARS);
  if (cleaned.length > PASTED_TEXT_NAME_MAX_CHARS) {
    const lastSpace = snippet.lastIndexOf(" ");
    if (lastSpace >= PASTED_TEXT_NAME_MAX_CHARS / 2) {
      snippet = snippet.slice(0, lastSpace);
    }
  }
  snippet = snippet.replace(/[\s.]+$/, "");
  return `${snippet.length > 0 ? snippet : PASTED_TEXT_FALLBACK_NAME}.txt`;
}

export function createPastedTextFile(
  text: string,
  lastModified = Date.now(),
): File {
  const file = new File([text], pastedTextFileName(text), {
    type: PASTED_TEXT_MIME,
    lastModified,
  });
  pastedTextFiles.add(file);
  pastedTextByFile.set(file, text);
  return file;
}

export function isPastedTextFile(file: File | undefined): boolean {
  return file !== undefined && pastedTextFiles.has(file);
}

export function pastedTextOf(file: File | undefined): string | undefined {
  return file === undefined ? undefined : pastedTextByFile.get(file);
}

const MAX_DRAFT_PASTE_CHARS = 250_000;

export function draftPasteOf(
  file: File | undefined,
  queryChat = false,
): string | undefined {
  const text = pastedTextOf(file);
  return text !== undefined &&
    (queryChat || text.length <= MAX_DRAFT_PASTE_CHARS)
    ? text
    : undefined;
}

const PASTED_TEXT_OPENING_CHARS = 8 * 1024;

export function pastedTextOpening(
  file: File | undefined,
  sentText: string | undefined,
): string {
  const text = pastedTextOf(file);
  if (text !== undefined) return text.slice(0, PASTED_TEXT_OPENING_CHARS);
  return attachmentContentSample(sentText ?? "", PASTED_TEXT_OPENING_CHARS);
}

export type ComposerPaste = { id: string; file: File; text: string };

export function composerPastes(
  attachments: readonly { readonly id: string }[],
): ComposerPaste[] {
  return attachments.flatMap((attachment) => {
    const file = (attachment as { file?: File }).file;
    const text = pastedTextOf(file);
    return file === undefined || text === undefined
      ? []
      : [{ id: attachment.id, file, text }];
  });
}

export function draftWithPastes(
  text: string,
  pastes: readonly ComposerPaste[],
): string {
  if (pastes.length === 0) return text;
  return [text, ...pastes.map((paste) => paste.text)]
    .filter((part) => part.trim().length > 0)
    .join("\n\n");
}

const MIN_INLINE_PASTE_CHARS = 80;
const INLINE_PASTE_EDGE_CHARS = 40;
const MAX_INLINE_PASTES = 20;
const inlinePastes: string[] = [];

/** Below the chip size a paste lands in the message text, where only this list tells it from typing. */
export function rememberInlinePaste(text: string): void {
  const paste = text.replace(/\r\n?/g, "\n").trim();
  if (paste.length < MIN_INLINE_PASTE_CHARS) return;
  inlinePastes.push(paste);
  if (inlinePastes.length > MAX_INLINE_PASTES) inlinePastes.shift();
}

export type DraftPart = { text: string; pasted: boolean };

export function isTypedPart({ text, pasted }: DraftPart): boolean {
  return !pasted && /\p{L}/u.test(text);
}

/** The draft cut where typing meets pasting. A paste edited since is found by its two ends. */
export function splitInlinePastes(text: string): DraftPart[] {
  const found: { start: number; end: number }[] = [];
  for (const paste of new Set(inlinePastes)) {
    const head = paste.slice(0, INLINE_PASTE_EDGE_CHARS);
    const tail = paste.slice(-INLINE_PASTE_EDGE_CHARS);
    for (let start = text.indexOf(head), end = 0; start >= 0; start = text.indexOf(head, end)) {
      if (text.startsWith(paste, start)) {
        end = start + paste.length;
      } else {
        // The ending can repeat inside the paste, so pass as many of them as the paste has.
        const copy = text.indexOf(paste, start + head.length);
        let last = -1;
        for (let at = paste.indexOf(tail, head.length); at >= 0; at = paste.indexOf(tail, at + 1)) {
          const next = text.indexOf(tail, last < 0 ? start + head.length : last + 1);
          if (next < 0 || (last >= 0 && copy >= 0 && next > copy)) break;
          last = next;
        }
        if (last < 0) break;
        end = last + tail.length;
      }
      found.push({ start, end });
    }
  }
  const parts: DraftPart[] = [];
  let at = 0;
  for (const { start, end } of found.sort((a, b) => a.start - b.start)) {
    if (end <= at) continue;
    if (start > at) parts.push({ text: text.slice(at, start), pasted: false });
    parts.push({ text: text.slice(Math.max(start, at), end), pasted: true });
    at = end;
  }
  if (at < text.length) parts.push({ text: text.slice(at), pasted: false });
  return parts;
}

/** The tag and size are the only paste markers that survive a reload. */
export function attachmentContentText(
  name: string,
  text: string,
  pasted: boolean,
  bytes?: number,
): string {
  if (!pasted) return `<attachment name=${name}>\n${text}\n</attachment>`;
  const size = bytes === undefined ? "" : ` bytes=${bytes}`;
  return `<${PASTED_TEXT_TAG} name=${name}${size}>\n${text}\n</${PASTED_TEXT_TAG}>`;
}

export function isPastedTextContent(text: string | undefined): boolean {
  return text?.startsWith(`<${PASTED_TEXT_TAG} name=`) === true;
}

// Header only, so the chip never walks every byte during render.
const PASTED_TEXT_BYTES_RE = /^<pasted_text name=[^\n>]* bytes=(\d+)>/;
const PASTED_TEXT_HEADER_SCAN_CHARS = 1024;

export function pastedTextContentBytes(
  content: string | undefined,
): number | undefined {
  if (content === undefined) return undefined;
  const bytes = PASTED_TEXT_BYTES_RE.exec(
    content.slice(0, PASTED_TEXT_HEADER_SCAN_CHARS),
  )?.[1];
  return bytes === undefined ? undefined : Number(bytes);
}

function attachmentBodyRange(content: string): { start: number; end: number } {
  const tag = content.startsWith("<attachment name=")
    ? "attachment"
    : isPastedTextContent(content)
      ? PASTED_TEXT_TAG
      : undefined;
  const headerEnd = tag === undefined ? -1 : content.indexOf("\n");
  if (headerEnd === -1) return { start: 0, end: content.length };

  const closing = `\n</${tag}>`;
  return {
    start: headerEnd + 1,
    end: content.endsWith(closing)
      ? Math.max(content.length - closing.length, headerEnd + 1)
      : content.length,
  };
}

export function attachmentContentSample(
  content: string,
  max: number = ATTACHMENT_SAMPLE_CHARS,
): string {
  const { start, end } = attachmentBodyRange(content);
  return content.slice(start, Math.min(end, start + max)).trim();
}

type AttachmentLike = {
  readonly content?: readonly {
    readonly type: string;
    readonly text?: string;
  }[];
};

export function attachmentsSample(
  attachments: readonly AttachmentLike[] | undefined,
): string {
  for (const attachment of attachments ?? []) {
    for (const part of attachment.content ?? []) {
      if (part.type !== "text" || part.text === undefined) continue;
      const sample = attachmentContentSample(part.text);
      if (sample.length > 0) return sample;
    }
  }
  return "";
}

export function unwrapPastedTextContent(content: string): string {
  if (!isPastedTextContent(content)) return content;
  const { start, end } = attachmentBodyRange(content);
  return content.slice(start, end);
}

export function pastedTextContentBody(content: string): string {
  return isPastedTextContent(content) ? unwrapPastedTextContent(content) : "";
}

export function attachmentsPastedText(
  attachments: readonly AttachmentLike[] | undefined,
): string {
  const bodies: string[] = [];
  for (const attachment of attachments ?? []) {
    for (const part of attachment.content ?? []) {
      if (part.type !== "text" || part.text === undefined) continue;
      const body = pastedTextContentBody(part.text);
      if (body.length > 0) bodies.push(body);
    }
  }
  return bodies.join("\n\n");
}

function clipboardText(clipboardData: DataTransfer): string {
  try {
    return clipboardData.getData("text/plain");
  } catch {
    return "";
  }
}

/** Attaches an oversized text paste. True means the caller must not paste. */
export function pasteLongTextAsFile(
  event: ClipboardTextPasteEvent,
  addFile: (file: File) => void | Promise<void>,
  onError?: () => void,
  minChars?: number,
  asMarkdown?: () => string | null,
): boolean {
  if (event.defaultPrevented) return false;
  const { clipboardData } = event;
  if (!clipboardData) return false;
  if (clipboardHasFileEntries(clipboardData)) return false;
  if (clipboardAdvertisesFiles(clipboardData)) return false;

  const text = asMarkdown?.() ?? clipboardText(clipboardData);
  if (!shouldAttachPastedText(text, minChars)) return false;

  let file: File;
  try {
    file = createPastedTextFile(text);
  } catch {
    return false;
  }

  event.preventDefault();
  try {
    void Promise.resolve(addFile(file)).catch(() => onError?.());
  } catch {
    // addFile can throw synchronously before returning a promise.
    onError?.();
  }
  return true;
}
