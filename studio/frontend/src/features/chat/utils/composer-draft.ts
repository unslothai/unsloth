// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { hasDraftFiles, keepDraftFiles, returnDraftFiles, takeDraftFiles } from "./draft-files.ts";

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

// An unsent chat turned temporary, by its address: its draft lives in this tab's memory only.
const TEMPORARY_DRAFT_ID_PREFIX = "temporary-";

export function isQueryDraftId(threadId: string | null | undefined): threadId is string {
  return threadId?.startsWith(QUERY_DRAFT_ID_PREFIX) ?? false;
}

export function isTemporaryDraft(idOrKey: string): boolean {
  // An address may hold a colon itself.
  return [idOrKey, idOrKey.slice(idOrKey.indexOf(":") + 1)].some((id) => id.startsWith(TEMPORARY_DRAFT_ID_PREFIX));
}

const NO_STORAGE = { getItem: () => null, setItem() {}, removeItem() {} };

function storageFor(key: string): Pick<Storage, "getItem" | "setItem" | "removeItem"> {
  if (isTemporaryDraft(key)) return NO_STORAGE;
  return isQueryDraftId(key.slice(key.indexOf(":") + 1)) ? window.sessionStorage : window.localStorage;
}

// What this tab last read from or wrote to each slot: anything else there is another tab's.
const seen = new Map<string, string | null>();

function readSlot(key: string): string | null {
  const value = storageFor(key).getItem(key);
  seen.set(key, value);
  return value;
}

function writeSlot(key: string, value: string | null): void {
  if (value) storageFor(key).setItem(key, value);
  else storageFor(key).removeItem(key);
  seen.set(key, value);
}

function slotIsOurs(key: string): boolean {
  try {
    return storageFor(key).getItem(key) === (seen.get(key) ?? null);
  } catch {
    return true;
  }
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
    raw = readSlot(key);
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

// A quota error here leaves the text draft untouched, hence separate slots.
export function writePasteDraft(key: string, pastes: readonly string[]): void {
  if (key === PASTE_DRAFT_KEY) latestPastes = [...pastes];
  else {
    if (deletedDraftIds.has(key.slice(LEGACY_PASTE_DRAFT_PREFIX.length))) return;
    perChatPastes.set(key, [...pastes]);
    if (pastes.length > 0) noteTyped(key.slice(LEGACY_PASTE_DRAFT_PREFIX.length));
  }
  try {
    writeSlot(key, pastes.length > 0 ? JSON.stringify(pastes) : null);
  } catch {
  }
}

// localStorage throws when unavailable or full, so all access is best-effort.
export function readComposerDraft(key: string): string | null {
  try {
    return readSlot(key);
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
    writeSlot(key, text || null);
  } catch {
  }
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

// A query or temporary chat keeps its own slot while sharing is on, so sharing never adopts (and deletes) it.
function noteTyped(threadId: string): void {
  if (!isQueryDraftId(threadId) && !isTemporaryDraft(threadId)) lastTypedDraftId = threadId;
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
  void keepDraftFiles(composerDraftKey(threadId), []);
  try {
    const textKey = `${LEGACY_DRAFT_PREFIX}${threadId}`;
    storageFor(textKey).removeItem(textKey);
    const pasteKey = `${LEGACY_PASTE_DRAFT_PREFIX}${threadId}`;
    storageFor(pasteKey).removeItem(pasteKey);
  } catch {
  }
}

type Draft = { text: string; pastes: string[]; files: Promise<readonly File[]> };
// What each of those chats held before, for turning Temporary off again; null once it is sent.
const beforeTemporary = new Map<string, Draft | null>();
const RETURNED = Symbol("draft of a chat that is no longer temporary");

export function temporaryDraftId(nonce: string | null | undefined): string | null {
  return nonce && beforeTemporary.has(nonce) ? TEMPORARY_DRAFT_ID_PREFIX + nonce : null;
}

export function isUnsentTemporaryChat(nonce: string | undefined): boolean {
  return nonce !== undefined && Boolean(beforeTemporary.get(nonce));
}

export function isSentTemporaryChat(nonce: string | null | undefined): boolean {
  return Boolean(nonce) && beforeTemporary.get(nonce as string) === null;
}

export function takeDraftIntoMemory(nonce: string): void {
  const from = isQueryDraftId(nonce) ? nonce : NEW_CHAT_DRAFT_ID;
  const to = TEMPORARY_DRAFT_ID_PREFIX + nonce;
  const textKey = composerDraftKey(from);
  const pasteKey = composerPasteDraftKey(from);
  const text = latestDraft(textKey);
  const pastes = latestPasteDraft(pasteKey);
  beforeTemporary.set(nonce, { text, pastes, files: takeDraftFiles(textKey, composerDraftKey(to)) });
  writeComposerDraft(composerDraftKey(to), text);
  writePasteDraft(composerPasteDraftKey(to), pastes);
  if (slotIsOurs(textKey)) writeComposerDraft(textKey, "");
  else perChatDrafts.delete(textKey);
  if (slotIsOurs(pasteKey)) writePasteDraft(pasteKey, []);
  else perChatPastes.delete(pasteKey);
  if (lastTypedDraftId === from) lastTypedDraftId = null;
}

/** False when another draft waits in its place: neither may replace the other. */
export function returnDraftFromMemory(nonce: string, shared: boolean): boolean {
  const before = beforeTemporary.get(nonce);
  if (!before) return true;
  const id = isQueryDraftId(nonce) ? nonce : NEW_CHAT_DRAFT_ID;
  const textKey = composerDraftKey(id, shared);
  const pasteKey = composerPasteDraftKey(id, shared);
  const waiting = shared
    ? latestDraft(textKey) || latestPasteDraft(pasteKey).length > 0
    : perChatDrafts.get(textKey) || perChatPastes.get(pasteKey)?.length;
  if (waiting || hasDraftFiles(textKey)) return false;
  if (shared) publishDraft(before.text, RETURNED);
  stageComposerDraft(textKey, before.text);
  if (before.text) writeComposerDraft(textKey, before.text);
  if (before.pastes.length > 0) writePasteDraft(pasteKey, before.pastes);
  returnDraftFiles(textKey, before.files);
  beforeTemporary.delete(nonce);
  dropPerChatDraft(TEMPORARY_DRAFT_ID_PREFIX + nonce);
  return true;
}

export function endTemporaryDraft(draftId: string): void {
  beforeTemporary.set(draftId.slice(TEMPORARY_DRAFT_ID_PREFIX.length), null);
  dropPerChatDraft(draftId);
}
