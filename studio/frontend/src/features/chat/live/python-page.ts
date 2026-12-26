// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A live block can hold only the name of a page that a tool saved. This finds the file it means.

import {
  SANDBOX_FILE_TOOLS,
  SANDBOX_RUN_TOOLS,
  type SandboxFile,
  isSandboxToolResult,
  replySandboxSession,
} from "../../../components/assistant-ui/sandbox-files.ts";
import { embedSandboxImages } from "../../../components/assistant-ui/sandbox-html-images.ts";
import type { SandboxHtmlTarget } from "../../../components/assistant-ui/sandbox-html-open.ts";
import { findLiveFences } from "./live-fences.ts";
import { fileNameOf, pageFileName } from "./live-text.ts";

/** A page in a chat's folder. Without a version it is the file as it is now. */
export type SavedPage = SandboxHtmlTarget & { version?: string };
export type LoadedPage = SavedPage & { source: string };
export type PageFault = "fileMissing" | "fileTooLarge" | "failed";

/** What this file needs of a message. */
export type MessageWithFiles = Parameters<typeof replySandboxSession>[0] & { id: string };

const VERSION_RE = /^[0-9a-f]{64}$/;
/** The server takes keys of up to 32 characters, and a page that is shown twice gets a number too. */
const KEY_LENGTH = 24;
/** Pictures can take a while over a network, and the page only says that it loads. */
const PICTURES_MS = 10_000;

/** The files that a tool call listed. */
function listedFiles(part: unknown): SavedPage[] {
  const { toolName, result } = part as { toolName?: unknown; result?: unknown };
  if (typeof toolName !== "string" || !SANDBOX_FILE_TOOLS.has(toolName) || !isSandboxToolResult(result)) return [];
  const { sessionId, files } = result as { sessionId: string; files?: SandboxFile[] | null };
  return (files ?? []).map(({ name, version = "" }) =>
    VERSION_RE.test(version) ? { sessionId, file: name, version } : { sessionId, file: name },
  );
}

/** The last one of that name. The whole path counts first, then only its last part. */
function newest(parts: readonly unknown[], path: string): SavedPage | undefined {
  const pages = parts.flatMap(listedFiles).reverse();
  const name = fileNameOf(path);
  return pages.find(({ file }) => file === path) ?? pages.find(({ file }) => fileNameOf(file) === name);
}

/**
 * Where the page may be that a block names, best first. Null for a block that holds its page itself.
 * It is the newest one saved before the block, in this reply or else in an earlier one.
 */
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
  const own = newest(before, path);
  if (own) return [own];
  const sessionId = replySandboxSession(messages[at]);
  const now = sessionId === undefined ? [] : [...new Set([path, fileNameOf(path)])].map((file) => ({ sessionId, file }));
  const earlier = newest(messages.slice(0, at).flatMap(({ parts }) => parts), path);
  if (!earlier) return now;
  // A call that overlapped another, or went on in the background, lists nothing. It may have saved the page.
  const unlisted = before.some((part) => {
    const { toolName } = part as { toolName?: unknown };
    return typeof toolName === "string" && SANDBOX_RUN_TOOLS.has(toolName) && listedFiles(part).length === 0;
  });
  return unlisted ? [...now, earlier] : [earlier];
}

/** The page's key, if it is known without the file. Then its saved height is known too. */
export function savedPageKey(page: SavedPage | undefined): string | null {
  return page?.version?.slice(0, KEY_LENGTH) ?? null;
}

/** Whether a live block of a reply shows this page as the reply left it, not as it was before a later change. */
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
      const { sessionId, file, version } = page;
      const query = new URLSearchParams({ session_id: sessionId, filename: file, ...(version && { version }) });
      const response = await fetchFile(`/api/inference/sandbox-page?${query}`);
      if (response.ok) return { ...page, source: await response.text() };
      if (response.status === 413) return "fileTooLarge";
      // 403 is a link that leaves the folder.
      if (response.status !== 404 && response.status !== 403) return "failed";
    }
    return "fileMissing";
  } catch {
    return "failed";
  }
}

/** The page with the pictures that were saved beside it. */
export function withPictures(
  source: string,
  target: SandboxHtmlTarget,
  fetchFile: typeof fetch,
  signal?: AbortSignal,
): Promise<string> {
  return embedSandboxImages(source, target, fetchFile, { signal, deadlineMs: PICTURES_MS }).catch(() => source);
}
