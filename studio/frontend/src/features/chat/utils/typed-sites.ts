// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sentMessageTexts } from "./message-recall.ts";

export type SiteChoice = { key: string; text: string; sites: string[] };
export type Submission = { text: string; sites: string[] };

const MAX_SITES = 8;
const FILE_NAME =
  /\.(?:csv|xlsx?|md|txt|docx?|pptx?|json|ya?ml|toml|ini|cfg|xml|html?|css|log|pdf|zip|gz|py|ipynb|[jt]sx?|cpp|hpp|rs|go|sh|gguf|safetensors|png|jpe?g|gif|webp|svg|mp[34]|wav)$/;

/** Websites in the text that the user may pick. Finding one allows nothing. */
export function suggestedHosts(text: string): string[] {
  const hosts = new Set<string>();
  for (const token of text.split(/[\s<>"(){}‘’“”[\]`]+/u)) {
    if (hosts.size === MAX_SITES) break;
    const start = Math.max(0, token.search(/https?:\/\//i));
    const value = token.slice(start).replace(/^[*_~',;:，；：、]+|[.,;:'!?。，；：、！？*_~]+$/gu, "");
    if (!/[.。]/.test(value)) continue;
    const link = /^https?:\/\//i.test(value);
    try {
      const { hostname, username, password } = new URL(link ? value : `https://${value}`);
      if (username || password || !/^[a-z0-9-]+(\.[a-z0-9-]+)+$/.test(hostname) || /^[\d.]+$/.test(hostname)) continue;
      if (!link && (!/\.(?:[a-z]{2,63}|xn--[a-z0-9-]+)$/.test(hostname) || FILE_NAME.test(hostname))) continue;
      hosts.add(hostname);
    } catch {
      // Still being typed.
    }
  }
  return [...hosts];
}

/** What the user picked, as long as `raw` is still the text it was picked for. */
export function submissionOf(choice: SiteChoice, raw: string, sent = raw): Submission | undefined {
  if (choice.sites.length === 0 || choice.text.trim() !== raw.trim()) return undefined;
  return { text: sent.trim(), sites: choice.sites };
}

const staged = new Map<string, Submission>();

export function stageSubmission(thread: string, submission: Submission | undefined): void {
  if (submission) staged.set(thread, submission);
  else staged.delete(thread);
}

type SentMessage = {
  role: string;
  content: readonly unknown[];
  metadata?: { custom?: Record<string, unknown> };
};

export function attachSubmission(message: SentMessage, thread: string): void {
  if (message.role !== "user") return;
  const submission = staged.get(thread);
  staged.delete(thread);
  const custom = message.metadata?.custom;
  if (submission && custom && submission.text === sentMessageTexts([message])[0]) custom.submission = submission;
}

/** The last user message, if its picked websites include this host. */
export function messageAllowing<T extends SentMessage>(host: string, messages: readonly T[]): T | undefined {
  const message = [...messages].reverse().find(({ role }) => role === "user");
  const submission = message?.metadata?.custom?.submission as Submission | undefined;
  if (!message || !submission || submission.text !== sentMessageTexts([message])[0]) return undefined;
  return submission.sites?.includes(host.toLowerCase().replace(/^www\./, "")) ? message : undefined;
}
