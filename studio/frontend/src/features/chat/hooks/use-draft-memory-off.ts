// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { composerDraftKey, draftFilesMemoryIsOff, draftMemoryIsOff, draftTextWaits, isQueryDraftId, keepDraftMemoryOff } from "../utils/composer-draft";
import { draftFiles, draftFilesRead } from "../utils/draft-files";

const linksShown = new Set<string>();
let slotShown: string | null = null;

/** For a draft that returns to its slot, which another new chat may show by now. */
export function returnDraftMemoryOff(key: string): void {
  keepDraftMemoryOff(key, true);
  if (slotShown === key) useChatRuntimeStore.getState().setDraftMemoryOff(true);
}

/** Memory turned off for an unsent chat comes back with the text, pastes or files that wait in it. */
export function useDraftMemoryOff(draftId: string | null, shareDraft: boolean, content: string): void {
  const off = useChatRuntimeStore((s) => s.draftMemoryOff.includes(""));
  // Each opened chat ends the choice in the store.
  const opened = useChatRuntimeStore((s) => s.activeThreadEpoch);
  const shown = useRef<string | null>(null);
  const reading = useRef<{ off: boolean } | null>(null);
  useEffect(
    () => () => {
      shown.current = null;
      reading.current = null;
      slotShown = null;
    },
    [],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: content only stores the choice again, as another tab may have changed it
  useEffect(() => {
    const key = draftId && composerDraftKey(draftId, shareDraft);
    const chat = key && `${key}:${opened}`;
    const same = shown.current === chat;
    shown.current = chat;
    slotShown = key;
    if (same) {
      const run = reading.current;
      if (run) run.off = off;
      // Memory on waits for the files, which may have been left with it off.
      if (key && (off || !run)) keepDraftMemoryOff(key, off);
      return;
    }
    reading.current = null;
    if (!draftId || !key) return;
    const restore = (wasOff: boolean) => useChatRuntimeStore.getState().setDraftMemoryOff(wasOff);
    // A link's text was not typed: when it opens, it takes the choice that was made.
    if (isQueryDraftId(draftId) && !linksShown.has(key)) {
      linksShown.add(key);
      if (off && draftTextWaits(key)) keepDraftMemoryOff(key, true);
    }
    const wasOff = draftMemoryIsOff(key);
    const filesOff = draftFilesMemoryIsOff(key);
    if (!filesOff && !off) return;
    const textWaits = draftTextWaits(key);
    if (textWaits) {
      restore(wasOff);
      if (wasOff === filesOff) return;
    }
    const run = { off: textWaits ? wasOff : off };
    reading.current = run;
    // A read that takes time only switches Memory off: something private can be added meanwhile.
    const atOnce = draftFilesRead(key);
    void draftFiles(key).then((files) => {
      const here = reading.current === run;
      if (here) reading.current = null;
      if (files.length > 0 && (filesOff || (atOnce && !draftTextWaits(key)))) {
        keepDraftMemoryOff(key, filesOff);
        if (here) restore(filesOff);
      } else {
        keepDraftMemoryOff(key, run.off);
      }
    });
  }, [draftId, shareDraft, content, off, opened]);
}

/** A saved chat or Compare can send a draft that keeps its choice for a new chat, which ends the choice. */
export function useSentDraftMemoryOff(key: string | null, content: string): void {
  useEffect(() => {
    // Read first: storage has to seed the choice together with the text.
    if (!key || !draftMemoryIsOff(key) || content) return;
    let current = true;
    // Later: an answer to a question empties the box just before the draft returns to it.
    const timer = setTimeout(async () => {
      if (draftTextWaits(key)) return;
      const files = await draftFiles(key);
      if (current && files.length === 0) keepDraftMemoryOff(key, false);
    }, 0);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [key, content]);
}
