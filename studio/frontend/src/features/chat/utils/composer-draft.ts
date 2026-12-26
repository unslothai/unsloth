// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { draftFiles, keepDraftFiles } from "./draft-files.ts";

// The chat-draft prefix is what account-transition.ts clears on account switches.
const DRAFT_KEY = "chat-draft:latest";
const PASTE_DRAFT_KEY = "chat-draft-pastes:latest";
const LEGACY_DRAFT_PREFIX = "chat-draft:";
const LEGACY_PASTE_DRAFT_PREFIX = "chat-draft-pastes:";
// Unsent New chat and Compare ids are minted per navigation; per-id slots would pile up unread.
export const NEW_CHAT_DRAFT_ID = "__new__";
export const NEW_COMPARE_DRAFT_ID = "__compare_new__";
// A `?q=` link's new chat: one slot per link, in this tab's session storage so unsent ones never pile up.
export const QUERY_DRAFT_ID_PREFIX = "query-";

export function isQueryDraftId(threadId: string | null | undefined): threadId is string {
  return threadId?.startsWith(QUERY_DRAFT_ID_PREFIX) ?? false;
}

function slotId(key: string): string {
  return key.slice(key.indexOf(":") + 1);
}

function storageFor(key: string): Storage {
  return isQueryDraftId(slotId(key)) ? window.sessionStorage : window.localStorage;
}

export function composerDraftKey(threadId: string, shared = false): string {
  return shared ? DRAFT_KEY : `${LEGACY_DRAFT_PREFIX}${threadId}`;
}

// Pastes get their own slot so typing never rewrites a paste that can run to megabytes.
export function composerPasteDraftKey(threadId: string, shared = false): string {
  return shared ? PASTE_DRAFT_KEY : `${LEGACY_PASTE_DRAFT_PREFIX}${threadId}`;
}

export function readPasteDraft(key: string): string[] {
  let raw: string | null = null;
  try {
    raw = storageFor(key).getItem(key);
  } catch {
    return [];
  }
  return parsePastes(raw);
}

function parsePastes(raw: string | null): string[] {
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((entry): entry is string => typeof entry === "string");
  } catch {
    return [];
  }
}

// This tab's pastes once it saves any, as `latest` is for its text.
let latestPastes: string[] | null = null;
const perChatPastes = new Map<string, string[]>();

export function latestPasteDraft(key = PASTE_DRAFT_KEY): string[] {
  if (key === PASTE_DRAFT_KEY) {
    return latestPastes !== null ? [...latestPastes] : readPasteDraft(key);
  }
  if (!perChatPastes.has(key)) perChatPastes.set(key, readPasteDraft(key));
  return [...perChatPastes.get(key)!];
}

/** Whether text or pastes wait in the slot. */
export function draftTextWaits(key: string): boolean {
  return latestDraft(key) !== "" || latestPasteDraft(LEGACY_PASTE_DRAFT_PREFIX + slotId(key)).length > 0;
}

// A quota error here leaves the text draft untouched, hence separate slots.
export function writePasteDraft(key: string, pastes: readonly string[]): void {
  if (key === PASTE_DRAFT_KEY) latestPastes = [...pastes];
  else {
    if (deletedDraftIds.has(key.slice(LEGACY_PASTE_DRAFT_PREFIX.length))) return;
    perChatPastes.set(key, [...pastes]);
    if (pastes.length > 0) noteTyped(key.slice(LEGACY_PASTE_DRAFT_PREFIX.length));
  }
  try {
    if (pastes.length > 0) {
      storageFor(key).setItem(key, JSON.stringify(pastes));
    } else {
      storageFor(key).removeItem(key);
    }
  } catch {
  }
}

// localStorage throws when unavailable or full, so all access is best-effort.
export function readComposerDraft(key: string): string | null {
  try {
    return storageFor(key).getItem(key);
  } catch {
    return null;
  }
}

// Typing inside the save debounce: this tab's cache shows it at once, so adoption takes it.
export function stageComposerDraft(key: string, text: string): void {
  if (key === DRAFT_KEY || deletedDraftIds.has(key.slice(LEGACY_DRAFT_PREFIX.length))) return;
  perChatDrafts.set(key, text);
  if (text) noteTyped(key.slice(LEGACY_DRAFT_PREFIX.length));
}

// A staged save whose slot was adopted (or deleted) since must not recreate it.
export function flushComposerDraft(key: string, text: string): void {
  if (key !== DRAFT_KEY && perChatDrafts.get(key) !== text) return;
  writeComposerDraft(key, text);
}

export function writeComposerDraft(key: string, text: string): void {
  if (key !== DRAFT_KEY) {
    if (deletedDraftIds.has(key.slice(LEGACY_DRAFT_PREFIX.length))) return;
    perChatDrafts.set(key, text);
  }
  try {
    if (text.length > 0) storageFor(key).setItem(key, text);
    else storageFor(key).removeItem(key);
  } catch {
  }
}

const MEMORY_OFF_PREFIX = "chat-draft-memory-off:";
// Storage seeds a tab once, as it does the text.
const memoryOff = new Map<string, boolean>();

/** Whether the draft in this slot was written with Memory off. */
export function draftMemoryIsOff(key: string): boolean {
  if (!memoryOff.has(key)) memoryOff.set(key, readComposerDraft(MEMORY_OFF_PREFIX + slotId(key)) !== null);
  return memoryOff.get(key)!;
}

export function keepDraftMemoryOff(key: string, off: boolean): void {
  if (off && deletedDraftIds.has(slotId(key))) return;
  memoryOff.set(key, off);
  const stored = MEMORY_OFF_PREFIX + slotId(key);
  try {
    if (off) storageFor(stored).setItem(stored, "1");
    else storageFor(stored).removeItem(stored);
  } catch {
    // This tab still has it.
  }
}

/** Goes with the text and pastes that replace those in the other slot. */
export function moveDraftMemoryOff(from: string, to: string): void {
  const off = draftMemoryIsOff(from);
  keepDraftMemoryOff(from, false);
  if (off || !draftMemoryIsOff(to)) {
    keepDraftMemoryOff(to, off);
    return;
  }
  // Files are not replaced, so theirs stays.
  void draftFiles(to).then((files) => {
    if (files.length === 0) keepDraftMemoryOff(to, false);
  });
}

// Adopts a per-chat draft as shared unless newer text waits, so upgrades keep unsent text.
export function adoptLegacyDraft(threadId: string | null, overwrite = false): boolean {
  // Text typed this session and not yet saved is newer than any old slot.
  if (latest && !overwrite) return false;
  const id = threadId ?? "__new__";
  try {
    const storage = window.localStorage;
    // This tab's copy first: another window may have written its own draft to the same slot since.
    const textKey = `${LEGACY_DRAFT_PREFIX}${id}`;
    const pasteKey = `${LEGACY_PASTE_DRAFT_PREFIX}${id}`;
    const cachedText = perChatDrafts.get(textKey);
    const cachedPastes = perChatPastes.get(pasteKey);
    const text = cachedText !== undefined ? cachedText || null : storageFor(textKey).getItem(textKey);
    const pastes =
      cachedPastes !== undefined
        ? cachedPastes.length > 0 ? JSON.stringify(cachedPastes) : null
        : storageFor(pasteKey).getItem(pasteKey);
    if (text === null && pastes === null) return false;
    let adopted = false;
    const prevText = storage.getItem(DRAFT_KEY);
    const prevPastes = storage.getItem(PASTE_DRAFT_KEY);
    if (overwrite || (prevText === null && prevPastes === null)) {
      try {
        if (text !== null) storage.setItem(DRAFT_KEY, text);
        else storage.removeItem(DRAFT_KEY);
        if (pastes !== null) storage.setItem(PASTE_DRAFT_KEY, pastes);
        else storage.removeItem(PASTE_DRAFT_KEY);
      } catch (error) {
        // All or nothing: a text-only copy would make the next try skip, dropping the paste.
        if (prevText === null) storage.removeItem(DRAFT_KEY);
        else storage.setItem(DRAFT_KEY, prevText);
        if (prevPastes === null) storage.removeItem(PASTE_DRAFT_KEY);
        else storage.setItem(PASTE_DRAFT_KEY, prevPastes);
        throw error;
      }
      adopted = true;
      // Seeded from what was adopted: another window's adoption may already have replaced storage.
      latest = text ?? "";
      seeded = null;
      latestPastes = parsePastes(pastes);
      moveDraftMemoryOff(textKey, DRAFT_KEY);
      // Moved, not copied: a copy left behind would return a prompt sent from the shared slot.
      dropPerChatDraft(id);
    }
    return adopted;
  } catch {
    return false;
  }
}

// Composers hear each other, not other tabs (#15782); the saved slot only seeds a tab once.
type DraftListener = (text: string, source: symbol) => void;
const draftListeners = new Set<DraftListener>();
let latest: string | null = null;
let seeded: string | null = null;
const perChatDrafts = new Map<string, string>();
// This tab's last-typed per-chat slot: what sharing adopts, even unmounted (Settings hides chat).
let lastTypedDraftId: string | null = null;

// A query chat keeps its own slot while sharing is on, so sharing never adopts (and deletes) it.
function noteTyped(threadId: string): void {
  if (!isQueryDraftId(threadId)) lastTypedDraftId = threadId;
}

export function adoptCurrentDraft(): boolean {
  // What this tab just typed wins over an older shared draft, including another window's (#15782).
  return lastTypedDraftId !== null && adoptLegacyDraft(lastTypedDraftId, true);
}

export function latestDraft(key = DRAFT_KEY): string {
  if (key !== DRAFT_KEY) {
    if (!perChatDrafts.has(key)) perChatDrafts.set(key, readComposerDraft(key) ?? "");
    return perChatDrafts.get(key)!;
  }
  if (latest !== null) return latest;
  seeded ??= readComposerDraft(DRAFT_KEY) ?? "";
  return seeded;
}

export function publishDraft(text: string, source: symbol): void {
  if (text === latest) return;
  latest = text;
  for (const listener of draftListeners) listener(text, source);
}

export function subscribeDraft(source: symbol, listener: (text: string) => void): () => void {
  const wrapped: DraftListener = (text, from) => {
    if (from !== source) listener(text);
  };
  draftListeners.add(wrapped);
  return () => draftListeners.delete(wrapped);
}

// A deleted chat's pending autosave can land after the delete; its slot stays closed.
const deletedDraftIds = new Set<string>();

export function clearComposerDraft(threadId: string): void {
  deletedDraftIds.add(threadId);
  dropPerChatDraft(threadId);
}

// While a delete is in flight: late writes are dropped, the draft survives a failed delete.
export function closeComposerDraft(threadId: string): void {
  deletedDraftIds.add(threadId);
}

export function composerDraftClosed(threadId: string): boolean {
  return deletedDraftIds.has(threadId);
}

export function reopenComposerDraft(threadId: string): void {
  deletedDraftIds.delete(threadId);
}

function dropPerChatDraft(threadId: string): void {
  if (lastTypedDraftId === threadId) lastTypedDraftId = null;
  perChatDrafts.delete(composerDraftKey(threadId));
  perChatPastes.delete(composerPasteDraftKey(threadId));
  keepDraftMemoryOff(composerDraftKey(threadId), false);
  void keepDraftFiles(composerDraftKey(threadId), []);
  try {
    const textKey = `${LEGACY_DRAFT_PREFIX}${threadId}`;
    storageFor(textKey).removeItem(textKey);
    const pasteKey = `${LEGACY_PASTE_DRAFT_PREFIX}${threadId}`;
    storageFor(pasteKey).removeItem(pasteKey);
  } catch {
  }
}
