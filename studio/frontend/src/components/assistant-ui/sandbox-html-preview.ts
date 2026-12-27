// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { SandboxFile } from "./sandbox-files.ts";

export const MAX_HTML_PREVIEW_CARDS = 3;

/** Mirrors _ARTIFACT_PAGE_MAX_BYTES in routes/inference.py. */
export const EXTERNAL_PAGE_MAX_BYTES = 8 * 1024 * 1024;

export const AUTO_OPEN_MAX_BYTES = EXTERNAL_PAGE_MAX_BYTES;

const SESSION_START_GRACE_MS = 1000;

const HTML_FILE = /[^/]\.html?$/i;

export function isPreviewableHtml(name: string): boolean {
  return HTML_FILE.test(name);
}

export function previewableHtmlFiles(files: readonly SandboxFile[]): SandboxFile[] {
  const seen = new Set<string>();
  return files.filter((file) => {
    if (!isPreviewableHtml(file.name) || seen.has(file.name)) return false;
    seen.add(file.name);
    return true;
  });
}

export function sandboxHtmlOpenKey(sessionId: string, file: string): string {
  return `sandbox:${sessionId}:${file}`;
}

export function sandboxHtmlLabels(file: string): { title: string; folder: string | null } {
  const cut = file.lastIndexOf("/");
  return cut === -1
    ? { title: file, folder: null }
    : { title: file.slice(cut + 1), folder: file.slice(0, cut) };
}

export type SandboxHtmlAutoOpenFacts = {
  messageCreatedAtMs: number | null;
  appSessionStartedAtMs: number;
  htmlFileCount: number;
  fileSizeBytes: number | null;
  liveReply: "writing" | "showsPage" | null;
  panelAvailable: boolean;
  openFilesInBrowser: boolean;
};

/** `wait`: the browser panel registers late. */
export type SandboxHtmlAutoOpen = "open" | "wait" | "declined" | "never";

export function sandboxHtmlAutoOpen(facts: SandboxHtmlAutoOpenFacts): SandboxHtmlAutoOpen {
  if (
    facts.messageCreatedAtMs === null ||
    facts.messageCreatedAtMs < facts.appSessionStartedAtMs - SESSION_START_GRACE_MS
  ) {
    return "never";
  }
  if (facts.htmlFileCount !== 1) return "never";
  if (facts.fileSizeBytes !== null && facts.fileSizeBytes > AUTO_OPEN_MAX_BYTES) return "never";
  if (facts.liveReply === "showsPage") return "never";
  if (facts.liveReply === "writing" || !facts.panelAvailable) return "wait";
  return facts.openFilesInBrowser ? "open" : "declined";
}

export type SandboxOpenFailure = "missing" | "failed";

export function sandboxOpenFailure(error: unknown): SandboxOpenFailure {
  const status = error instanceof Error ? /^HTTP (\d{3})$/.exec(error.message)?.[1] : undefined;
  return status === "404" || status === "410" ? "missing" : "failed";
}
