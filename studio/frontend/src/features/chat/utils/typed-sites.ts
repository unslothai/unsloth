// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sentMessageTexts } from "./message-recall.ts";

const LABEL = "[a-z0-9-]+(?:_+[a-z0-9-]+)*";
const HOST = `${LABEL}(?:\\.${LABEL})*`;
const ADDRESS = new RegExp(`(?:((?:^|https?:)//)(?:[^/@]*@)?)?(${HOST})(:\\d+)?`, "gi");
const ONE_ADDRESS = new RegExp(`^(?:(?:https?:)?//(?:[^\\s/@]*@)?)?(${HOST})(?::\\d+)?(?:[/?#]\\S*)?$`, "i");
const SIDE_CHARS = 24;
const SHORT_MESSAGE_CHARS = 300;

type Address = { site: string; start: number; end: number };
/** What stood around an address in text the user did not write, by site. */
const outside = new Map<string, Set<string>>();
/** Typed letter by letter just now, so the same words pasted before no longer count. */
let byHand = "";

const lines = (text: string) => text.replace(/\r\n?/g, "\n");
const siteOf = (host: string) => host.toLowerCase().replace(/^www\./, "");

function addressesIn(text: string): Address[] {
  const found: Address[] = [];
  for (const { 0: word, index: start } of text.matchAll(/[\w.~:/?#@!$&*+,;=%-]+/g)) {
    if (!/[.:/]|localhost/i.test(word)) continue;
    for (const [, scheme, host, port] of word.matchAll(ADDRESS)) {
      if (scheme || host.includes(".") || (port && /[a-z]/i.test(host)) || /^localhost$/i.test(host)) {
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

/** Null when the text holds no address. */
export function typedSitesIn(raw: string): string[] | null {
  const text = lines(raw);
  for (const address of addressesIn(byHand)) {
    for (let size = SIDE_CHARS; size > 0; size--) {
      for (const key of around(byHand, address, size)) outside.get(address.site)?.delete(key);
    }
  }
  const addresses = addressesIn(text);
  const typed = new Set<string>();
  for (const address of addresses) {
    if (!typed.has(address.site) && !cameFromOutside(text, address)) typed.add(address.site);
  }
  return addresses.length > 0 ? [...typed] : null;
}

let copied: { text: string; typed: string[] } | null = null;

/** `plain` is the clipboard's own text when formatting changed what goes into the box. */
export function notePastedText(text: string, plain = text): void {
  // People paste an address alone to ask about it, so that counts as naming it.
  const alone = ONE_ADDRESS.exec(plain.trim());
  const own = copied && lines(plain) === copied.text ? copied.typed : alone ? [siteOf(alone[1])] : [];
  noteOutsideText(text, own);
}

export function watchPastes(): void {
  if (typeof document === "undefined") return;
  for (const type of ["copy", "cut", "dragstart"]) {
    document.addEventListener(type, ({ target }) => {
      const { value, readOnly, selectionStart, selectionEnd } = target as HTMLTextAreaElement;
      if (!value || readOnly || selectionStart === selectionEnd) return;
      copied = { text: value.slice(selectionStart, selectionEnd), typed: typedSitesIn(value) ?? [] };
    }, true);
  }
  document.addEventListener("input", (event) => {
    const { inputType, data } = event as InputEvent;
    byHand = inputType === "deleteContentBackward" ? byHand.slice(0, -1) : data?.length === 1 ? byHand + data : "";
  }, true);
  for (const type of ["paste", "drop"]) {
    document.addEventListener(type, (event) => {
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

/** Messages from before the mark count as typed when they are one short line. */
function typedSitesOf(message: SentMessage): string[] {
  const marked = message.metadata?.custom?.typedSites;
  if (Array.isArray(marked)) return marked;
  const text = textOf(message);
  return text.length <= SHORT_MESSAGE_CHARS && !text.includes("\n") ? addressesIn(text).map(({ site }) => site) : [];
}

/** Before a sent message goes back into the box. */
export function noteSentMessage(message: SentMessage): void {
  noteOutsideText(textOf(message), typedSitesOf(message));
}

export function userTypedHost(host: string, messages: readonly SentMessage[]): boolean {
  return messages.some((message) => typedSitesOf(message).includes(siteOf(host)));
}
