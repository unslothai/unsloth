// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { composerDraftKey, draftFilesMemoryIsOff, draftMemoryIsOff, draftTextWaits, isQueryDraftId, keepDraftMemoryOff } from "../utils/composer-draft";
import { draftFiles } from "../utils/draft-files";

const linksShown = new Set<string>();
let slotShown: string | null = null;

/** The files of a chat that was opened: `off` is shown meanwhile, `before` is what it was. */
type Reading = { off: boolean; before: boolean; choices: readonly string[]; chosen: boolean; added: boolean };

/** For a draft that returns to its slot, which another new chat may show by now. */
export function returnDraftMemoryOff(key: string): void {
  keepDraftMemoryOff(key, true);
  if (slotShown === key) useChatRuntimeStore.getState().setDraftMemoryOff(true);
}

/** Memory turned off for an unsent chat comes back with the text, pastes or files that wait in it. */
export function useDraftMemoryOff(draftId: string | null, shareDraft: boolean, content: string): void {
  const choices = useChatRuntimeStore((s) => s.draftMemoryOff);
  // Each opened chat ends the choice in the store.
  const opened = useChatRuntimeStore((s) => s.activeThreadEpoch);
  const shown = useRef<string | null>(null);
  const reading = useRef<Reading | null>(null);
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
    const run = reading.current;
    if (same) {
      const off = choices.includes("");
      if (run) {
        run.chosen ||= choices !== run.choices;
        run.added ||= content !== "";
        run.off = off;
      }
      // Memory on waits for the files, which may have been left with it off.
      if (key && (off || !run)) keepDraftMemoryOff(key, off);
      return;
    }
    reading.current = null;
    const restore = (off: boolean) => useChatRuntimeStore.getState().setDraftMemoryOff(off);
    // Off that was only shown for a read does not go along to the next chat.
    const off = choices.includes("") && (!run || run.chosen || run.before);
    if (!off && choices.includes("")) restore(false);
    if (!draftId || !key) return;
    // A link's text was not typed: when it opens, it takes the choice that was made.
    if (isQueryDraftId(draftId) && !linksShown.has(key)) {
      linksShown.add(key);
      if (off && draftTextWaits(key)) keepDraftMemoryOff(key, true);
    }
    const wasOff = draftMemoryIsOff(key);
    const filesOff = draftFilesMemoryIsOff(key);
    if (!filesOff && !off) return;
    const textWaits = draftTextWaits(key);
    // Off until the files are read: they can be sent before this knows them.
    const shownOff = !textWaits || wasOff;
    restore(shownOff);
    if (textWaits && wasOff === filesOff) return;
    const next: Reading = { off: shownOff, before: textWaits ? wasOff : off, choices: useChatRuntimeStore.getState().draftMemoryOff, chosen: false, added: false };
    reading.current = next;
    void draftFiles(key).then((files) => {
      const here = reading.current === next;
      if (here) reading.current = null;
      if (!next.chosen) next.off = files.length > 0 ? filesOff || next.added : next.before;
      keepDraftMemoryOff(key, next.off);
      if (here) restore(next.off);
    });
  }, [draftId, shareDraft, content, choices, opened]);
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
