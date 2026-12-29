// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sentMessageTexts } from "./message-recall.ts";

const LABEL = String.raw`[\p{L}\p{M}\p{N}\p{So}-]+(?:[_‘’“”]+[\p{L}\p{M}\p{N}\p{So}-]+)*`;
const HOST = `${LABEL}(?:[.。．｡]${LABEL})*`;
const ADDRESS = new RegExp(`(?:((?:^|https?:)//)(?:[^/@]*@)?)?(${HOST})(:\\d+)?`, "giu");
const ONE_ADDRESS = new RegExp(`^(?:(?:https?:)?//(?:[^\\s/@]*@)?)?(${HOST})(?::\\d+)?(?:[/?#]\\S*)?$`, "iu");
const SIDE_CHARS = 24;
const SHORT_MESSAGE_CHARS = 300;

type Address = { site: string; start: number; end: number };
const outside = new Map<string, Set<string>>();
let byHand = "";

const lines = (text: string) => text.replace(/\r\n?/g, "\n");
function siteOf(host: string): string {
  if (/\P{ASCII}/u.test(host)) {
    try {
      host = new URL(`https://${host}`).hostname;
    } catch {
      return host;
    }
  }
  return host.toLowerCase().replace(/^www\./, "");
}

function addressesIn(text: string): Address[] {
  const found: Address[] = [];
  for (const { 0: word, index: start } of text.matchAll(/[\p{L}\p{M}\p{N}\p{So}‘’“”_.。．｡~:/?#@!$&*+,;=%-]+/gu)) {
    if (!/[.。．｡:/]|localhost/i.test(word)) continue;
    for (const [, scheme, host, port] of word.matchAll(ADDRESS)) {
      if (scheme || /[.。．｡]/.test(host) || (port && /[a-z]/i.test(host)) || /^localhost$/i.test(host)) {
        found.push({ site: siteOf(host), start, end: start + word.length });
      }
    }
  }
  return found;
}

function around(text: string, { start, end }: Address, size = SIDE_CHARS): string[] {
  const sides = [`<${text.slice(Math.max(0, start - size), start)}`, `>${text.slice(end, end + size)}`];
  return [...sides, `=${text.slice(start, Math.min(end, start + size))}`];
}

export function noteOutsideText(raw: string, own: readonly string[] = []): void {
  // Blank edges are cut off when the message is sent.
  const text = lines(raw).trim();
  for (const address of addressesIn(text)) {
    if (own.includes(address.site)) continue;
    const [before, after, word] = around(text, address);
    const sides = [before, after].filter((side) => side.slice(1).trim());
    const known = outside.get(address.site) ?? new Set();
    for (const key of sides.length > 0 ? sides : [word]) known.add(key);
    outside.set(address.site, known);
  }
}

function cameFromOutside(text: string, address: Address): boolean {
  const known = outside.get(address.site);
  for (let size = known ? SIDE_CHARS : 0; size > 0; size--) {
    if (around(text, address, size).some((key) => known?.has(key))) return true;
  }
  return false;
}

export function typedSitesIn(raw: string): string[] | null {
  const text = lines(raw);
  for (const address of outside.size ? addressesIn(byHand) : []) {
    const known = outside.get(address.site);
    if (!known) continue;
    for (let size = SIDE_CHARS; size > 0; size--) {
      for (const key of around(byHand, address, size)) known.delete(key);
    }
    if (!known.size) outside.delete(address.site);
  }
  const addresses = addressesIn(text);
  const typed = new Set<string>();
  for (const address of addresses) {
    if (!typed.has(address.site) && !cameFromOutside(text, address)) typed.add(address.site);
  }
  return addresses.length > 0 ? [...typed] : null;
}

let copied: { text: string; typed: string[] } | null = null;

export function notePastedText(text: string, plain = text): void {
  // People paste an address alone to ask about it, so that counts as naming it.
  const alone = ONE_ADDRESS.exec(plain.trim());
  const own = copied && lines(plain) === copied.text ? copied.typed : alone ? [siteOf(alone[1])] : [];
  noteOutsideText(text, own);
}

function isPrompt(target: EventTarget | null): target is HTMLTextAreaElement {
  return (target as Element | null)?.matches?.(
    ".aui-composer-input, .aui-edit-composer-input, [data-queue-item-id] textarea, textarea[data-chat-prompt]",
  ) === true;
}

export function watchPastes(): void {
  if (typeof document === "undefined") return;
  for (const type of ["copy", "cut", "dragstart"]) {
    document.addEventListener(type, ({ target }) => {
      copied = null;
      if (!isPrompt(target)) return;
      const { value, readOnly, selectionStart, selectionEnd } = target;
      if (!value || readOnly || selectionStart === selectionEnd) return;
      copied = { text: value.slice(selectionStart, selectionEnd), typed: typedSitesIn(value) ?? [] };
    }, true);
  }
  document.addEventListener("input", (event) => {
    if (!isPrompt(event.target)) return;
    const { inputType, data } = event as InputEvent;
    byHand = inputType === "deleteContentBackward" ? byHand.slice(0, -1) : data?.length === 1 ? byHand + data : "";
  }, true);
  for (const type of ["paste", "drop"]) {
    document.addEventListener(type, (event) => {
      if (!isPrompt(event.target)) return;
      const data = (event as ClipboardEvent).clipboardData ?? (event as DragEvent).dataTransfer;
      notePastedText(data?.getData("text/plain") ?? "");
    }, true);
  }
}

type SentMessage = {
  role: string;
  content: readonly unknown[];
  metadata?: { custom?: Record<string, unknown> };
};

const textOf = (message: SentMessage) => sentMessageTexts([message])[0] ?? "";

export function markTypedSites(message: SentMessage): void {
  const sites = typedSitesIn(textOf(message));
  byHand = "";
  if (sites && message.metadata?.custom) message.metadata.custom.typedSites = sites;
}

function typedSitesOf(message: SentMessage): string[] {
  if (message.role !== "user") return [];
  const marked = message.metadata?.custom?.typedSites;
  if (Array.isArray(marked)) return marked;
  const text = textOf(message);
  return text.length <= SHORT_MESSAGE_CHARS && !text.includes("\n") ? addressesIn(text).map(({ site }) => site) : [];
}

export function noteSentMessage(message: SentMessage): void {
  noteOutsideText(textOf(message), typedSitesOf(message));
}

export function userTypedHost(host: string, messages: readonly SentMessage[]): boolean {
  const site = siteOf(host);
  return messages.some((message) => typedSitesOf(message).includes(site));
}
