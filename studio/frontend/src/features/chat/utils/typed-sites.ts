// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sentMessageTexts } from "./message-recall.ts";

// Links are suggestions for a user choice. Text origin never grants network access.
type Range = [number, number];
type Draft = { text: string; pasted: Range[] };
export type Submission = {
  text: string;
  pasted: Range[];
  sites: string[];
};
const drafts = new Map<string, Draft>();
const pending = new Map<string, { data: Submission; expiry: ReturnType<typeof setTimeout> }>();
const editors = new WeakMap<
  HTMLTextAreaElement,
  {
    key: string;
    before: Draft;
    start: number;
    end: number;
    history: Draft[];
  }
>();

export function suggestedSites(text: string): string[] {
  const sites = new Set<string>();
  for (const token of text.split(/[\s<>"(){}‘’“”\[\]`]+/u)) {
    if (sites.size === 8) break;
    const link = Math.max(0, token.search(/https?:\/\//i));
    const value = token.slice(link).replace(/^[*_~',;:，；：、]+|[.,;:'!?。，；：、！？*_~]+$/gu, "");
    if (!value.includes(".") && !value.includes("。")) continue;
    try {
      const url = new URL(
        /^https?:\/\//i.test(value) ? value : "https://" + value,
      );
      if (
        url.username ||
        url.password ||
        !["http:", "https:"].includes(url.protocol)
      )
        continue;
      if (!/^[a-z0-9.-]+$/.test(url.hostname)) continue;
      if (!url.hostname.includes(".") || /^\d+(\.\d+)*$/.test(url.hostname))
        continue;
      if (
        !/^https?:\/\//i.test(value) &&
        (!/\.(?:[a-z]{2,63}|xn--[a-z0-9-]+)$/.test(url.hostname) ||
          /\.(?:csv|xlsx?|md|txt|docx?|pptx?|json|pdf|zip|py|js|ts|png|jpe?g)$/.test(
            url.hostname,
          ))
      )
        continue;
      sites.add(url.hostname.replace(/^www\./, ""));
    } catch {
      /* An incomplete address cannot be selected. */
    }
  }
  return [...sites];
}

function save(key: string, draft: Draft) {
  drafts.delete(key);
  if (draft.text) drafts.set(key, draft);
  if (drafts.size > 64) drafts.delete(drafts.keys().next().value!);
}

export function restoreOrigins(key: string, text: string, raw: string | null) {
  try {
    const saved = JSON.parse(raw ?? "null");
    if (
      saved?.text === text &&
      Array.isArray(saved.pasted) &&
      saved.pasted.every(
        (v: unknown) =>
          Array.isArray(v) &&
          v.length === 2 &&
          v.every(Number.isSafeInteger) &&
          v[0] >= 0 &&
          v[0] < v[1] &&
          v[1] <= text.length,
      )
    ) {
      save(key, { text, pasted: saved.pasted });
      return;
    }
  } catch {
    /* Discard stale records. */
  }
  drafts.delete(key);
}

export function savedOrigins(key: string, text: string): string | null {
  const draft = drafts.get(key);
  return draft?.text === text && draft.pasted.length
    ? JSON.stringify(draft)
    : null;
}

function isPrompt(target: EventTarget | null): target is HTMLTextAreaElement {
  return (
    (target as HTMLElement | null)?.matches?.("textarea[data-origin-key]") ===
    true
  );
}

export function watchPastes(): void {
  if (typeof document === "undefined") return;
  document.addEventListener(
    "beforeinput",
    ({ target }) => {
      if (!isPrompt(target)) return;
      const key = target.dataset.originKey!;
      const known = drafts.get(key);
      const before: Draft =
        known?.text === target.value
          ? known
          : {
              text: target.value,
              pasted: target.value ? [[0, target.value.length]] : [],
            };
      const previous = editors.get(target);
      const history = previous?.key === key ? previous.history : [];
      editors.set(target, {
        key,
        before,
        start: target.selectionStart,
        end: target.selectionEnd,
        history,
      });
    },
    true,
  );
  document.addEventListener(
    "input",
    (event) => {
      const target = event.target;
      if (!isPrompt(target)) return;
      const state = editors.get(target);
      if (!state || state.key !== target.dataset.originKey) return;
      const { key, before, history } = state;
      const text = target.value;
      const kind = (event as InputEvent).inputType ?? "";
      const restored =
        kind.startsWith("history") &&
        [...history].reverse().find((d) => d.text === text);
      if (before.text.length < 32768) history.push(before);
      if (history.length > 32) history.shift();
      if (restored) return save(key, restored);
      let a = 0,
        tail = 0;
      while (a < state.start && text[a] === before.text[a]) a++;
      while (
        tail < before.text.length - state.end &&
        tail < text.length - a &&
        text[text.length - tail - 1] ===
          before.text[before.text.length - tail - 1]
      )
        tail++;
      const b = text.length - tail;
      const delta = text.length - before.text.length;
      const pasted: Range[] = [];
      for (const [start, end] of before.pasted) {
        if (start < a) pasted.push([start, Math.min(a, end)]);
        if (end > b - delta)
          pasted.push([Math.max(b, start + delta), end + delta]);
      }
      if (
        b > a &&
        !["insertText", "insertCompositionText", "insertLineBreak"].includes(
          kind,
        )
      ) {
        pasted.push([a, b]);
      }
      save(key, { text, pasted: pasted.sort(([a], [b]) => a - b) });
    },
    true,
  );
}

export function submission(
  key: string,
  raw: string,
  sites: string[],
): Submission {
  const text = raw.trim();
  const draft = drafts.get(key);
  const left = raw.length - raw.trimStart().length;
  const pasted: Range[] = [];
  if (draft?.text === raw) {
    for (const [start, end] of draft.pasted) {
      const a = Math.max(start - left, 0),
        b = Math.min(end - left, text.length);
      if (a < b) pasted.push([a, b]);
    }
  }
  return {
    text,
    pasted,
    sites: sites.filter((site) => suggestedSites(text).includes(site)),
  };
}

export function withPastedFiles(typed: Submission, prompt: string): Submission {
  const start = typed.text.length;
  const pasted: Range[] = start < prompt.length ? [...typed.pasted, [start, prompt.length]] : typed.pasted;
  return { ...typed, text: prompt, pasted };
}

function takeSubmission(thread: string) {
  const staged = pending.get(thread);
  if (!staged) return;
  pending.delete(thread);
  clearTimeout(staged.expiry);
  return staged.data;
}

export function stageSubmission(thread: string, data: Submission) {
  takeSubmission(thread);
  // Drop abandoned sends. Successful appends release the draft immediately.
  const expiry = setTimeout(() => {
    if (pending.get(thread)?.data === data) pending.delete(thread);
  }, 60000);
  pending.set(thread, { data, expiry });
}

type SentMessage = {
  role: string;
  content: readonly unknown[];
  metadata?: { custom?: Record<string, unknown> };
};

export function markTypedSites(message: SentMessage, thread: string): void {
  if (message.role !== "user") return;
  const data = takeSubmission(thread);
  const custom = message.metadata?.custom;
  if (data && custom && data.text === sentMessageTexts([message])[0])
    custom.submission = data;
}

export function userTypedHost(
  host: string,
  messages: readonly SentMessage[],
): boolean {
  const message = [...messages].reverse().find((m) => m.role === "user");
  const data = message?.metadata?.custom?.submission as Submission | undefined;
  return (
    !!message &&
    !!data &&
    data.text === sentMessageTexts([message])[0] &&
    Array.isArray(data.sites) &&
    data.sites.includes(host.toLowerCase().replace(/^www\./, ""))
  );
}
