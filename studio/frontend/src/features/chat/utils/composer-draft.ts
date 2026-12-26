// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { forgetDraftFiles, hasDraftFiles, keepDraftFiles, returnDraftFiles, takeDraftFiles } from "./draft-files.ts";

// account-transition.ts clears the chat-draft prefix on account switch.
const DRAFT_KEY = "chat-draft:latest";
const PASTE_DRAFT_KEY = "chat-draft-pastes:latest";
const LEGACY_DRAFT_PREFIX = "chat-draft:";
const LEGACY_PASTE_DRAFT_PREFIX = "chat-draft-pastes:";
export const NEW_CHAT_DRAFT_ID = "__new__";
export const NEW_COMPARE_DRAFT_ID = "__compare_new__";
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

let latestPastes: string[] | null = null;
const perChatPastes = new Map<string, string[]>();

export function latestPasteDraft(key = PASTE_DRAFT_KEY): string[] {
  if (key === PASTE_DRAFT_KEY) {
    return latestPastes !== null ? [...latestPastes] : readPasteDraft(key);
  }
  if (!perChatPastes.has(key)) perChatPastes.set(key, readPasteDraft(key));
  return [...perChatPastes.get(key)!];
}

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

export function readComposerDraft(key: string): string | null {
  try {
    return readSlot(key);
  } catch {
    return null;
  }
}

export function stageComposerDraft(key: string, text: string): void {
  if (key === DRAFT_KEY || deletedDraftIds.has(key.slice(LEGACY_DRAFT_PREFIX.length))) return;
  perChatDrafts.set(key, text);
  if (text) noteTyped(key.slice(LEGACY_DRAFT_PREFIX.length));
}

// A staged save must not recreate an adopted or deleted slot.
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

export function adoptLegacyDraft(threadId: string | null, overwrite = false): boolean {
  if (latest && !overwrite) return false;
  const id = threadId ?? "__new__";
  try {
    const storage = window.localStorage;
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
        // All or nothing: a text-only copy makes the next try drop the paste.
        if (prevText === null) storage.removeItem(DRAFT_KEY);
        else storage.setItem(DRAFT_KEY, prevText);
        if (prevPastes === null) storage.removeItem(PASTE_DRAFT_KEY);
        else storage.setItem(PASTE_DRAFT_KEY, prevPastes);
        throw error;
      }
      adopted = true;
      latest = text ?? "";
      seeded = null;
      latestPastes = parsePastes(pastes);
      // Moved, so a prompt sent from the shared slot cannot return.
      dropPerChatDraft(id);
    }
    return adopted;
  } catch {
    return false;
  }
}

type DraftListener = (text: string, source: symbol) => void;
const draftListeners = new Set<DraftListener>();
let latest: string | null = null;
let seeded: string | null = null;
const perChatDrafts = new Map<string, string>();
let lastTypedDraftId: string | null = null;

// Query and temporary chats keep own slots, so sharing never deletes one.
function noteTyped(threadId: string): void {
  if (!isQueryDraftId(threadId) && !isTemporaryDraft(threadId)) lastTypedDraftId = threadId;
}

export function adoptCurrentDraft(): boolean {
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

// Late autosaves must not reopen a deleted chat's slot.
const deletedDraftIds = new Set<string>();

export function clearComposerDraft(threadId: string): void {
  deletedDraftIds.add(threadId);
  dropPerChatDraft(threadId);
}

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
  const waiting = () => latestDraft(textKey) !== "" || latestPasteDraft(pasteKey).length > 0 || hasDraftFiles(textKey);
  if (!waiting() && !(slotIsOurs(textKey) && slotIsOurs(pasteKey))) {
    // Another tab saved something there since: read it again.
    if (shared) latest = seeded = latestPastes = null;
    perChatDrafts.delete(textKey);
    perChatPastes.delete(pasteKey);
    forgetDraftFiles(textKey);
  }
  if (waiting()) return false;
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
