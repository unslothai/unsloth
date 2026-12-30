// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  SANDBOX_FILE_TOOLS,
  type SandboxFile,
  folderSession,
  isSandboxToolResult,
  replySandboxSession,
} from "../../../components/assistant-ui/sandbox-files.ts";
import { embedSandboxImages } from "../../../components/assistant-ui/sandbox-html-images.ts";
import type { SandboxHtmlTarget } from "../../../components/assistant-ui/sandbox-html-open.ts";
import { EXTERNAL_PAGE_MAX_BYTES } from "../../../components/assistant-ui/sandbox-html-preview.ts";
import { findLiveFences } from "./live-fences.ts";
import { fileNameOf, pageFileName } from "./live-text.ts";

export type SavedPage = SandboxHtmlTarget & { version?: string; fault?: PageFault };
export type LoadedPage = SavedPage & { source: string };
export type PageFault = "fileMissing" | "fileTooLarge" | "failed";

export type MessageWithFiles = Parameters<typeof replySandboxSession>[0] & { id: string };

const VERSION_RE = /^[0-9a-f]{64}$/;
const KEY_LENGTH = 24;
const PICTURES_MS = 10_000;

function listedFiles(part: unknown): SavedPage[] {
  const { toolName, result } = part as { toolName?: unknown; result?: unknown };
  if (typeof toolName !== "string" || !SANDBOX_FILE_TOOLS.has(toolName) || !isSandboxToolResult(result)) return [];
  const sessionId = folderSession(result);
  if (result.filesUncertain) return [{ sessionId, file: "", fault: "fileMissing" }];
  const { files } = result as { files?: SandboxFile[] | null };
  const pictures = files?.[0]?.pictures;
  const page = (file: string, version?: string | null, size?: number | null): SavedPage => {
    if (version === "too-large" || (size ?? 0) > EXTERNAL_PAGE_MAX_BYTES) {
      return { sessionId, file, fault: "fileTooLarge" };
    }
    if (version === undefined) return { sessionId, file };
    return typeof version === "string" && VERSION_RE.test(version)
      ? { sessionId, file, version, ...(pictures && { pictures }) }
      : { sessionId, file, fault: "fileMissing" };
  };
  const pages = (files ?? []).map(({ name, version, size }) => page(name, version, size));
  if (pictures && pages[0]) pages[0].pictures = pictures;
  const other = files?.[0]?.otherPages;
  if (other && typeof other === "object" && !Array.isArray(other)) {
    for (const [name, version] of Object.entries(other)) pages.push(page(name, version));
  }
  return pages;
}

function atBlock(page: SavedPage, newestFirst: SavedPage[]): SavedPage[] {
  const updates = new Set<Record<string, string>>();
  for (const row of newestFirst) {
    if (row === page) break;
    if (row.sessionId !== page.sessionId) continue;
    if (!row.file) return [];
    if (page.version && row.pictures) updates.add(row.pictures);
  }
  if (!updates.size) return [page];
  const pictures = Object.assign(Object.create(null), page.pictures);
  for (const update of [...updates].reverse()) Object.assign(pictures, update);
  return [{ ...page, pictures }];
}

export function savedPages(
  source: string,
  messages: readonly MessageWithFiles[],
  messageId: string,
  partIndex: number,
): SavedPage[] | null {
  const named = pageFileName(source);
  if (named === null) return null;
  const at = messages.findIndex(({ id }) => id === messageId);
  if (at === -1) return [];
  const path = named
    .split(/[\\/]/)
    .filter((part) => part && part !== ".")
    .join("/");
  const before = messages[at].parts.slice(0, partIndex);
  const current = before.flatMap(listedFiles).reverse();
  const own = current.find(({ file }) => file === path);
  if (own) return atBlock(own, current);
  const sessionId = replySandboxSession(messages[at], partIndex);
  // Overlapping project calls have no file receipts. The current file may be another chat's.
  const now = sessionId && !sessionId.startsWith("project-") ? [{ sessionId, file: path }] : [];
  const previous = messages.slice(0, at).flatMap(({ parts }) => parts.flatMap(listedFiles)).reverse();
  const all = [...current, ...previous];
  let earlier = previous.find(({ file }) => file === path);
  if (!earlier) {
    const name = fileNameOf(path);
    const matches = all.filter(({ file }) => fileNameOf(file) === name);
    const newest = matches[0];
    if (!newest) return now[0] && name !== path ? [...now, { ...now[0], file: name }] : now;
    if (matches.some(({ file }) => file !== newest.file)) return now;
    earlier = newest;
  }
  return atBlock(earlier, all);
}

export function savedPageKey(page: SavedPage | undefined): string | null {
  return page?.version?.slice(0, KEY_LENGTH) ?? null;
}

export function showsPage(
  parts: readonly { type: string; text?: string }[],
  file: string,
  pages?: boolean,
): boolean {
  const changes = parts.flatMap(listedFiles).filter((page) => page.file === file);
  const version = changes.pop()?.version;
  const isLast = (page: SavedPage) => !page.version || !version || page.version === version;
  return parts.some(
    ({ type, text }, index) =>
      type === "text" &&
      findLiveFences(text ?? "", pages).some(
        ({ kind, source }) =>
          kind === "page" &&
          savedPages(source, [{ id: "", parts }], "", index)?.some((page) => page.file === file && isLast(page)),
      ),
  );
}

export async function loadSavedPage(
  pages: readonly SavedPage[],
  fetchFile: (address: string) => Promise<Response>,
): Promise<LoadedPage | PageFault> {
  try {
    for (const page of pages) {
      if (page.fault) return page.fault;
      const { sessionId, file, version } = page;
      const query = new URLSearchParams({ session_id: sessionId, filename: file, ...(version && { version }) });
      const response = await fetchFile(`/api/inference/sandbox-page?${query}`);
      if (response.ok) {
        const { decodeHtmlAttachmentBytes } = await import("../attachment-content.ts");
        return { ...page, source: decodeHtmlAttachmentBytes(new Uint8Array(await response.arrayBuffer())) };
      }
      if (response.status === 413) return "fileTooLarge";
      if (response.status !== 404 && response.status !== 403) return "failed";
    }
    return "fileMissing";
  } catch {
    return "failed";
  }
}

export function withPictures(
  source: string,
  target: SandboxHtmlTarget,
  fetchFile: typeof fetch,
  signal?: AbortSignal,
): Promise<string> {
  return embedSandboxImages(source, target, fetchFile, { signal, deadlineMs: PICTURES_MS }).catch(() => source);
}
