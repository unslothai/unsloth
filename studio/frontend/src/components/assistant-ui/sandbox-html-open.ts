// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Each open re-reads the file, so a page the model edited shows the edit.

import { fileReadId } from "../../features/browser/file-read-order.ts";
import {
  type SandboxOpenFailure,
  sandboxHtmlLabels,
  sandboxHtmlOpenKey,
  sandboxOpenFailure,
} from "./sandbox-html-preview.ts";

export type HtmlView = "preview" | "source";

export type SandboxHtmlPorts = {
  load: (sessionId: string, file: string) => Promise<Blob>;
  openPage: (page: {
    sandbox: SandboxHtmlTarget;
    code: string;
    readId?: number;
    name: string;
    key: string;
    view: HtmlView;
    /** Re-reads the file; the opened tab's Reload uses it. */
    refetch?: () => Promise<Blob>;
  }) => void;
};

export type SandboxHtmlTarget = { sessionId: string; file: string };

/** False once the chat that asked is no longer on screen. */
export type StillWanted = () => boolean;

export type SandboxHtmlOpenResult =
  | { ok: true }
  | { ok: false; reason: SandboxOpenFailure | "too-large" };

export type SandboxHtmlTextResult =
  | { ok: true; text: string }
  | { ok: false; reason: SandboxOpenFailure | "too-large" };

export function createSandboxHtmlOpener(ports: SandboxHtmlPorts) {
  // Overlapping opens of one file share a fetch.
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
        // The size the tool result gave can be stale or absent.
        if (target.maxBytes !== undefined && blob.size > target.maxBytes) {
          return { ok: false, reason: "too-large" };
        }
        const code = await blob.text();
        // The tab would otherwise land in whichever chat is now showing.
        if (target.stillWanted && !target.stillWanted()) return { ok: true };
        ports.openPage({
          sandbox: { sessionId: target.sessionId, file: target.file },
          code,
          readId: fileReadId(blob),
          name: sandboxHtmlLabels(target.file).title,
          key: sandboxHtmlOpenKey(target.sessionId, target.file),
          view: target.view,
          refetch: () => ports.load(target.sessionId, target.file),
        });
        return { ok: true };
      } catch (error) {
        return { ok: false, reason: sandboxOpenFailure(error) };
      }
    },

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

export function createAutoOpenRegistry() {
  const claimed = new Set<string>();
  return {
    claim(key: string): boolean {
      if (claimed.has(key)) return false;
      claimed.add(key);
      return true;
    },
  };
}

/** App-session lifetime: returning to a chat must not reopen its page. */
export const sandboxHtmlAutoOpens = createAutoOpenRegistry();

/** Per tool call, so a later call in the same reply that rewrites the page opens it again. */
export function autoOpenClaimKey(
  messageId: string,
  toolCallId: string | null,
  sessionId: string,
  file: string,
): string {
  return `${messageId}|${toolCallId ?? ""}|${sandboxHtmlOpenKey(sessionId, file)}`;
}
