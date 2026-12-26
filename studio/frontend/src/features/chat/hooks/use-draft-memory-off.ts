// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { composerDraftKey, composerPasteDraftKey, isQueryDraftId, latestDraft, latestPasteDraft, readComposerDraft } from "../utils/composer-draft";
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

/** Memory turned off for an unsent chat comes back with the text, pastes or files that wait in it. */
export function useDraftMemoryOff(draftId: string | null, shareDraft: boolean, content: string): void {
  const off = useChatRuntimeStore((s) => s.draftMemoryOff.includes(""));
  // Each opened chat ends the choice in the store.
  const opened = useChatRuntimeStore((s) => s.activeThreadEpoch);
  const shown = useRef<string | null>(null);
  const reading = useRef(false);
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
    const key = composerDraftKey(draftId, shareDraft);
    if (latestDraft(key) || latestPasteDraft(composerPasteDraftKey(draftId, shareDraft)).length > 0) {
      turnOff();
      return;
    }
    reading.current = true;
    void draftFiles(key).then((files) => {
      if (shown.current !== chat) return;
      reading.current = false;
      if (files.length > 0) turnOff();
      else keep(draftId, false);
    });
  }, [draftId, shareDraft, content, off, opened]);
}
