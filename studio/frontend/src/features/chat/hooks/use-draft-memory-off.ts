// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { composerDraftKey, composerPasteDraftKey, isQueryDraftId, latestDraft, latestPasteDraft, NEW_CHAT_DRAFT_ID, readComposerDraft } from "../utils/composer-draft";
import { draftFiles } from "../utils/draft-files";

const KEY_PREFIX = "chat-draft-memory-off:";
// Storage seeds a tab once, as it does the text.
const kept = new Map<string, boolean>();

function isKept(draftId: string): boolean {
  if (!kept.has(draftId)) kept.set(draftId, readComposerDraft(KEY_PREFIX + draftId) !== null);
  return kept.get(draftId)!;
}

function keep(draftId: string, off: boolean): void {
  kept.set(draftId, off);
  try {
    const storage = isQueryDraftId(draftId) ? window.sessionStorage : window.localStorage;
    if (off) storage.setItem(KEY_PREFIX + draftId, "1");
    else storage.removeItem(KEY_PREFIX + draftId);
  } catch {
    // This tab still has it.
  }
}

export function keepDraftMemoryOff(draftId: string): void {
  keep(draftId, true);
}

function textWaits(draftId: string, shareDraft: boolean): boolean {
  return latestDraft(composerDraftKey(draftId, shareDraft)) !== "" || latestPasteDraft(composerPasteDraftKey(draftId, shareDraft)).length > 0;
}

/** Memory turned off for an unsent chat comes back with the text, pastes or files that wait in it. */
export function useDraftMemoryOff(draftId: string | null, shareDraft: boolean, content: string): void {
  const off = useChatRuntimeStore((s) => s.draftMemoryOff.includes(""));
  // Each opened chat ends the choice in the store.
  const opened = useChatRuntimeStore((s) => s.activeThreadEpoch);
  const shown = useRef<string | null>(null);
  const reading = useRef(false);
  useEffect(
    () => () => {
      shown.current = null;
    },
    [],
  );
  useEffect(() => {
    const chat = draftId && `${draftId}:${opened}`;
    const same = shown.current === chat;
    shown.current = chat;
    if (!draftId) return;
    if (same) {
      if (content && !reading.current) keep(draftId, off);
      return;
    }
    reading.current = false;
    if (!isKept(draftId)) return;
    const turnOff = () => useChatRuntimeStore.getState().setDraftMemoryOff(true);
    if (textWaits(draftId, shareDraft)) {
      turnOff();
      return;
    }
    reading.current = true;
    void draftFiles(composerDraftKey(draftId, shareDraft)).then((files) => {
      if (shown.current !== chat) return;
      reading.current = false;
      if (files.length > 0) turnOff();
      else keep(draftId, false);
    });
  }, [draftId, shareDraft, content, off, opened]);
}

/** A saved chat or Compare can send the draft a new chat shares with it, which ends the new chat's choice. */
export function useSharedDraftMemoryOff(shared: boolean, content: string): void {
  useEffect(() => {
    // Read first: storage has to seed the choice together with the text.
    if (!shared || !isKept(NEW_CHAT_DRAFT_ID) || content) return;
    let current = true;
    // Later: an answer to a question empties the box just before the draft returns to it.
    const timer = setTimeout(async () => {
      if (textWaits(NEW_CHAT_DRAFT_ID, true)) return;
      const files = await draftFiles(composerDraftKey(NEW_CHAT_DRAFT_ID, true));
      if (current && files.length === 0) keep(NEW_CHAT_DRAFT_ID, false);
    }, 0);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [shared, content]);
}
