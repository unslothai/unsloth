// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Opens a tool-written HTML file from its current bytes. The file is the source of truth:
// nothing is cached between opens, so a page the model edited shows the edit when reopened.

import {
  type SandboxOpenFailure,
  sandboxHtmlLabels,
  sandboxHtmlOpenKey,
  sandboxOpenFailure,
} from "./sandbox-html-preview.ts";

export type HtmlView = "preview" | "source";

/** What the opener needs from outside: the authenticated fetch and the browser panel. */
export type SandboxHtmlPorts = {
  load: (sessionId: string, file: string) => Promise<Blob>;
  openTab: (
    input: { blob: Blob; name: string; contentType: string; key: string },
    view: HtmlView,
  ) => void;
};

export type SandboxHtmlTarget = { sessionId: string; file: string };

/** Asked once the bytes are in: false when the chat that asked is no longer the one on screen. */
export type StillWanted = () => boolean;

export type SandboxHtmlOpenResult =
  | { ok: true }
  | { ok: false; reason: SandboxOpenFailure | "too-large" };

export type SandboxHtmlTextResult =
  | { ok: true; text: string }
  | { ok: false; reason: SandboxOpenFailure | "too-large" };

export function createSandboxHtmlOpener(ports: SandboxHtmlPorts) {
  // One fetch per file at a time: a double click, or a click landing on the auto-open, shares it.
  const loading = new Map<string, Promise<Blob>>();
  const load = ({ sessionId, file }: SandboxHtmlTarget): Promise<Blob> => {
    const key = sandboxHtmlOpenKey(sessionId, file);
    const current = loading.get(key);
    if (current) return current;
    const started = ports.load(sessionId, file).finally(() => {
      if (loading.get(key) === started) loading.delete(key);
    });
    loading.set(key, started);
    return started;
  };

  return {
    async open(
      target: SandboxHtmlTarget & { view: HtmlView; stillWanted?: StillWanted; maxBytes?: number },
    ): Promise<SandboxHtmlOpenResult> {
      try {
        const blob = await load(target);
        // For a page opening by itself: the size its tool result gave can be stale or absent.
        if (target.maxBytes !== undefined && blob.size > target.maxBytes) {
          return { ok: false, reason: "too-large" };
        }
        // The browser opens a tab in whichever chat is showing: a page fetched for a chat the
        // reader has left would land in the next one.
        if (target.stillWanted && !target.stillWanted()) return { ok: true };
        ports.openTab(
          {
            blob,
            name: sandboxHtmlLabels(target.file).title,
            // The route serves every non-image as octet-stream; the tab renders it as a page.
            contentType: "text/html",
            key: sandboxHtmlOpenKey(target.sessionId, target.file),
          },
          target.view,
        );
        return { ok: true };
      } catch (error) {
        return { ok: false, reason: sandboxOpenFailure(error) };
      }
    },

    /** The page as text. `maxBytes` is checked on the bytes read: the size a chip shows can be stale. */
    async readText(target: SandboxHtmlTarget & { maxBytes?: number }): Promise<SandboxHtmlTextResult> {
      try {
        const blob = await load(target);
        if (target.maxBytes !== undefined && blob.size > target.maxBytes) {
          return { ok: false, reason: "too-large" };
        }
        return { ok: true, text: await blob.text() };
      } catch (error) {
        return { ok: false, reason: sandboxOpenFailure(error) };
      }
    },
  };
}

export type SandboxHtmlOpener = ReturnType<typeof createSandboxHtmlOpener>;

/** Remembers which tool calls' pages were already offered, so a remounted message never opens one again. */
export function createAutoOpenRegistry() {
  const claimed = new Set<string>();
  return {
    /** True the first time only. */
    claim(key: string): boolean {
      if (claimed.has(key)) return false;
      claimed.add(key);
      return true;
    },
  };
}

/** Lives as long as the app session. A chat switch does not clear it: coming back must not reopen the page. */
export const sandboxHtmlAutoOpens = createAutoOpenRegistry();

/** Per tool call: a later call in the same reply that rewrites the page shows the rewrite. */
export function autoOpenClaimKey(
  messageId: string,
  toolCallId: string | null,
  sessionId: string,
  file: string,
): string {
  return `${messageId}|${toolCallId ?? ""}|${sandboxHtmlOpenKey(sessionId, file)}`;
}
