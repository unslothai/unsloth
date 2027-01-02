// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { addDraftFiles, adoptDraftFiles, draftFiles, savedFilesAreOurs, forgetDraftFiles, hasDraftFiles, keepDraftFiles, returnDraftFiles, takeDraftFiles } from "./draft-files.ts";

// account-transition.ts clears chat-draft prefix on account switch.
const DRAFT_KEY = "chat-draft:latest";
export { DRAFT_KEY as SHARED_DRAFT_KEY };
const PASTE_DRAFT_KEY = "chat-draft-pastes:latest";
const LEGACY_DRAFT_PREFIX = "chat-draft:";
const LEGACY_PASTE_DRAFT_PREFIX = "chat-draft-pastes:";
export const NEW_CHAT_DRAFT_ID = "__new__";
export const NEW_COMPARE_DRAFT_ID = "__compare_new__";
export const QUERY_DRAFT_ID_PREFIX = "query-";

const TEMPORARY_DRAFT_ID_PREFIX = "temporary-";

export function isQueryDraftId(threadId: string | null | undefined): threadId is string {
  return threadId?.startsWith(QUERY_DRAFT_ID_PREFIX) ?? false;
}

function slotId(key: string): string {
  return key.slice(key.indexOf(":") + 1);
}

export function isTemporaryDraft(idOrKey: string): boolean {
  return idOrKey.startsWith(TEMPORARY_DRAFT_ID_PREFIX) || slotId(idOrKey).startsWith(TEMPORARY_DRAFT_ID_PREFIX);
}

type DraftStorage = Pick<Storage, "getItem" | "setItem" | "removeItem">;
const NO_STORAGE = { getItem: () => null, setItem() {}, removeItem() {} };

function storageFor(key: string): DraftStorage {
  if (isTemporaryDraft(key)) return NO_STORAGE;
  return isQueryDraftId(slotId(key)) ? window.sessionStorage : window.localStorage;
}

const seen = new Map<string, string | null>();

export function readComposerDraft(key: string): string | null {
  try {
    const value = storageFor(key).getItem(key);
    seen.set(key, value);
    return value;
  } catch {
    return null;
  }
}

function storeSlot(storage: DraftStorage, key: string, value: string | null): void {
  if (value === null) storage.removeItem(key);
  else storage.setItem(key, value);
}

function writeSlot(key: string, value: string | null): void {
  storeSlot(storageFor(key), key, value);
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
  return parsePastes(readComposerDraft(key));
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

// A thread runtime keeps its attachments across composer remounts. The same
// File can also be attached again, or restored in several threads at once.
const sharedAttachments = new WeakMap<File, Set<string>>();
const refusedShared = new WeakSet<File>();

export function rememberSharedAttachment(file: File, id: string): void {
  const ids = sharedAttachments.get(file) ?? new Set<string>();
  ids.add(id);
  sharedAttachments.set(file, ids);
  refusedShared.delete(file);
}

// A chat that refused the file cannot have sent it.
export function refuseSharedFile(file: File): void {
  refusedShared.add(file);
}

export function wasSharedAttachment(file: File, id: string): boolean {
  return !refusedShared.has(file) && (sharedAttachments.get(file)?.has(id) ?? false);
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

export function draftTextWaits(key: string): boolean {
  return latestDraft(key) !== "" || latestPasteDraft(composerPasteDraftKey(slotId(key))).length > 0;
}

export function writePasteDraft(key: string, pastes: readonly string[]): void {
  if (key === PASTE_DRAFT_KEY) latestPastes = [...pastes];
  else {
    const id = slotId(key);
    if (deletedDraftIds.has(id)) return;
    perChatPastes.set(key, [...pastes]);
    if (pastes.length > 0) noteTyped(id);
  }
  try {
    writeSlot(key, pastes.length > 0 ? JSON.stringify(pastes) : null);
  } catch {
  }
}

export function stageComposerDraft(key: string, text: string): void {
  const id = slotId(key);
  if (key === DRAFT_KEY || deletedDraftIds.has(id)) return;
  perChatDrafts.set(key, text);
  if (text) noteTyped(id);
}

// Staged saves must not recreate adopted or deleted slots.
export function flushComposerDraft(key: string, text: string): void {
  if (key !== DRAFT_KEY && perChatDrafts.get(key) !== text) return;
  writeComposerDraft(key, text);
}

export function writeComposerDraft(key: string, text: string): void {
  if (key !== DRAFT_KEY) {
    if (deletedDraftIds.has(slotId(key))) return;
    perChatDrafts.set(key, text);
  }
  try {
    writeSlot(key, text || null);
  } catch {
  }
  if (text) storeMemoryOff(key);
}

const MEMORY_OFF_PREFIX = "chat-draft-memory-off:";
// Storage seeds a tab once, as it does the text.
const memoryOff = new Map<string, boolean>();
const pendingFiles = new Map<string, Promise<readonly File[]>>();

export function draftMemoryIsOff(key: string): boolean {
  if (!memoryOff.has(key)) memoryOff.set(key, readComposerDraft(MEMORY_OFF_PREFIX + slotId(key)) !== null);
  return memoryOff.get(key)! || pendingFiles.has(key);
}

export function keepDraftMemoryOff(key: string, off: boolean): void {
  if (off && deletedDraftIds.has(slotId(key))) return;
  pendingFiles.delete(key);
  memoryOff.set(key, off);
  storeMemoryOff(key);
}

// Store Off at once, On only over this tab's own draft: another tab may have stored a private one.
function storeMemoryOff(key: string): void {
  const off = memoryOff.get(key);
  if (off === undefined || pendingFiles.has(key)) return;
  const stored = MEMORY_OFF_PREFIX + slotId(key);
  if (off) {
    // A new token invalidates pending clears in other tabs.
    try {
      storageFor(stored).setItem(stored, String(Math.random()));
    } catch {}
    return;
  }
  const token = readComposerDraft(stored);
  if (token === null) return;
  void savedFilesAreOurs(key).then((filesAreOurs) => {
    if (!filesAreOurs || readComposerDraft(stored) !== token || memoryOff.get(key) !== false) return;
    try {
      if ((storageFor(key).getItem(key) ?? "") !== latestDraft(key)) return;
      const pasteKey = composerPasteDraftKey(slotId(key));
      const pastes = parsePastes(storageFor(pasteKey).getItem(pasteKey));
      if (JSON.stringify(pastes) === JSON.stringify(latestPasteDraft(pasteKey))) storageFor(stored).removeItem(stored);
    } catch {}
  });
}

/** Until files save, a tab with older ones can clear the choice, so store Off again after. */
export async function saveDraftFiles(key: string, files: readonly File[], append = false): Promise<void> {
  await (append ? addDraftFiles : keepDraftFiles)(key, files);
  if (draftMemoryIsOff(key) && !pendingFiles.has(key)) keepDraftMemoryOff(key, true);
}

export function moveDraftMemoryOff(from: string, to: string): void {
  const off = draftMemoryIsOff(from);
  keepDraftMemoryOff(from, false);
  if (off || !draftMemoryIsOff(to)) return keepDraftMemoryOff(to, off);
  keepMemoryOffForFiles(to, draftFiles(to));
}

function keepMemoryOffForFiles(to: string, pending: Promise<readonly File[]>): void {
  memoryOff.set(to, false);
  pendingFiles.set(to, pending);
  void pending.then((files) => {
    if (pendingFiles.get(to) === pending) keepDraftMemoryOff(to, files.length > 0);
  });
}

export function pendingMemoryFiles(key: string) {
  return pendingFiles.get(key);
}

export function adoptLegacyDraft(threadId: string | null, overwrite = false): boolean {
  if (latest && !overwrite) return false;
  const id = threadId ?? NEW_CHAT_DRAFT_ID;
  try {
    const storage = window.localStorage;
    const textKey = composerDraftKey(id);
    const pasteKey = composerPasteDraftKey(id);
    const cachedText = perChatDrafts.get(textKey);
    const cachedPastes = perChatPastes.get(pasteKey);
    const text = cachedText !== undefined ? cachedText || null : storageFor(textKey).getItem(textKey);
    const pastes =
      cachedPastes !== undefined
        ? cachedPastes.length > 0 ? JSON.stringify(cachedPastes) : null
        : storageFor(pasteKey).getItem(pasteKey);
    if (text === null && pastes === null) return false;
    const prevText = storage.getItem(DRAFT_KEY);
    const prevPastes = storage.getItem(PASTE_DRAFT_KEY);
    if (!overwrite && (prevText !== null || prevPastes !== null)) return false;
    try {
      storeSlot(storage, DRAFT_KEY, text);
      storeSlot(storage, PASTE_DRAFT_KEY, pastes);
    } catch {
      // A partial copy would block the next adoption attempt.
      storeSlot(storage, DRAFT_KEY, prevText);
      storeSlot(storage, PASTE_DRAFT_KEY, prevPastes);
      return false;
    }
    latest = text ?? "";
    seeded = null;
    latestPastes = parsePastes(pastes);
    const off = draftMemoryIsOff(textKey);
    const adopted = adoptDraftFiles(textKey, DRAFT_KEY);
    dropPerChatDraft(id, true);
    if (off) {
      keepDraftMemoryOff(DRAFT_KEY, true);
      void keepMemoryOffWithFiles(textKey, adopted);
    } else {
      const stored = MEMORY_OFF_PREFIX + slotId(DRAFT_KEY);
      const sharedOff = draftMemoryIsOff(DRAFT_KEY) || readComposerDraft(stored) !== null;
      keepMemoryOffForFiles(DRAFT_KEY, adopted.then((files) =>
        sharedOff || readComposerDraft(stored) !== null ? files : [],
      ));
    }
    return true;
  } catch {
    return false;
  }
}

// Files that could not move stay private in the first chat.
async function keepMemoryOffWithFiles(key: string, adopted: Promise<unknown>): Promise<void> {
  keepDraftMemoryOff(key, true);
  const stored = MEMORY_OFF_PREFIX + slotId(key);
  const token = readComposerDraft(stored);
  await adopted;
  if (memoryOff.get(DRAFT_KEY)) storeMemoryOff(DRAFT_KEY);
  if (hasDraftFiles(key) || readComposerDraft(stored) !== token) return;
  memoryOff.delete(key);
  try {
    storageFor(stored).removeItem(stored);
  } catch {}
}

type DraftListener = (text: string, source: symbol) => void;
const draftListeners = new Set<DraftListener>();
let latest: string | null = null;
let seeded: string | null = null;
const perChatDrafts = new Map<string, string>();
let lastTypedDraftId: string | null = null;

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

// A selection belongs to its source chat even when typed drafts are shared.
const QUOTE_PREFIX = "chat-draft-quotes:";

export function readQuoteDraft(threadId: string): string | null {
  return readComposerDraft(QUOTE_PREFIX + threadId);
}

export function saveQuoteDraft(threadId: string, value: string | null): void {
  const key = QUOTE_PREFIX + threadId;
  if (composerDraftClosed(threadId) || !slotIsOurs(key)) return;
  try {
    writeSlot(key, value);
  } catch {}
}

export function clearComposerDraft(threadId: string): void {
  deletedDraftIds.add(threadId);
  dropPerChatDraft(threadId);
  try {
    writeSlot(QUOTE_PREFIX + threadId, null);
  } catch {}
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

function dropPerChatDraft(threadId: string, movingFiles = false): void {
  if (lastTypedDraftId === threadId) lastTypedDraftId = null;
  const textKey = composerDraftKey(threadId);
  const pasteKey = composerPasteDraftKey(threadId);
  perChatDrafts.delete(textKey);
  perChatPastes.delete(pasteKey);
  memoryOff.delete(textKey);
  pendingFiles.delete(textKey);
  if (!movingFiles) void keepDraftFiles(textKey, []);
  try {
    for (const key of [textKey, pasteKey, MEMORY_OFF_PREFIX + threadId]) storageFor(key).removeItem(key);
  } catch {}
}

type Draft = { text: string; pastes: string[]; files: Promise<readonly File[]>; memoryOff: boolean };
const beforeTemporary = new Map<string, Draft | null>();
const RETURNED = Symbol("draft of a chat that is no longer temporary");

export function temporaryDraftId(nonce: string | null | undefined): string | null {
  return nonce && beforeTemporary.has(nonce) ? TEMPORARY_DRAFT_ID_PREFIX + nonce : null;
}

export function isSentTemporaryChat(nonce: string | null | undefined): boolean {
  return !!nonce && beforeTemporary.get(nonce) === null;
}

export function takeDraftIntoMemory(nonce: string): void {
  const from = isQueryDraftId(nonce) ? nonce : NEW_CHAT_DRAFT_ID;
  const to = TEMPORARY_DRAFT_ID_PREFIX + nonce;
  const textKey = composerDraftKey(from);
  const pasteKey = composerPasteDraftKey(from);
  const text = latestDraft(textKey);
  const pastes = latestPasteDraft(pasteKey);
  const off = draftMemoryIsOff(textKey);
  beforeTemporary.set(nonce, { text, pastes, files: takeDraftFiles(textKey, composerDraftKey(to)), memoryOff: off });
  writeComposerDraft(composerDraftKey(to), text);
  writePasteDraft(composerPasteDraftKey(to), pastes);
  if (slotIsOurs(textKey)) writeComposerDraft(textKey, "");
  else perChatDrafts.delete(textKey);
  if (slotIsOurs(pasteKey)) writePasteDraft(pasteKey, []);
  else perChatPastes.delete(pasteKey);
  if (off && perChatDrafts.has(textKey) && perChatPastes.has(pasteKey)) keepDraftMemoryOff(textKey, false);
  else memoryOff.delete(textKey);
  if (lastTypedDraftId === from) lastTypedDraftId = null;
}

export function returnDraftFromMemory(nonce: string, shared: boolean): boolean {
  const before = beforeTemporary.get(nonce);
  if (!before) return true;
  const id = isQueryDraftId(nonce) ? nonce : NEW_CHAT_DRAFT_ID;
  const textKey = composerDraftKey(id, shared);
  const pasteKey = composerPasteDraftKey(id, shared);
  const waiting = () => draftTextWaits(textKey) || hasDraftFiles(textKey);
  if (waiting()) return false;
  memoryOff.delete(textKey);
  if (!(slotIsOurs(textKey) && slotIsOurs(pasteKey))) {
    if (shared) latest = seeded = latestPastes = null;
    perChatDrafts.delete(textKey);
    perChatPastes.delete(pasteKey);
    forgetDraftFiles(textKey);
  }
  if (waiting()) return false;
  if (before.memoryOff) keepDraftMemoryOff(textKey, true);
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
