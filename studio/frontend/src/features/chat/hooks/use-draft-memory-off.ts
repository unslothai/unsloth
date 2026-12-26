// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { composerDraftKey, draftMemoryIsOff, draftTextWaits, isQueryDraftId, keepDraftMemoryOff, pendingMemoryFiles } from "../utils/composer-draft";
import { draftFiles } from "../utils/draft-files";

const linksShown = new Set<string>();
// By each message box that has one: a side chat has none.
const slotsShown = new Set<{ key: string }>();

/** The read of an opened chat's files. It counts only if nothing was chosen, or added with Memory off, meanwhile. */
type Reading = { before: boolean; choices: readonly string[]; initial: string; added: boolean };

function syncDraftMemoryOff(key: string, off: boolean): void {
  keepDraftMemoryOff(key, off);
  if ([...slotsShown].some((slot) => slot.key === key)) useChatRuntimeStore.getState().setDraftMemoryOff(off);
}

export function returnDraftMemoryOff(key: string): void {
  syncDraftMemoryOff(key, true);
}

/** The box keeps its files when its draft slot changes, so Memory off goes with them, unless opening another chat takes them out. */
export function useFilesDraftMemoryOff(key: string | null, hasFiles: boolean): void {
  const slot = useRef(key);
  const cameOff = useRef(false);
  useEffect(() => {
    if (key && cameOff.current && hasFiles) returnDraftMemoryOff(key);
    cameOff.current = slot.current !== null && slot.current !== key && hasFiles && draftMemoryIsOff(slot.current);
    slot.current = key;
  });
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
    },
    [],
  );
  const key = draftId && composerDraftKey(draftId, shareDraft);
  useEffect(() => {
    if (!key) return;
    const slot = { key };
    slotsShown.add(slot);
    return () => void slotsShown.delete(slot);
  }, [key]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: content only stores the choice again, as another tab may have changed it
  useEffect(() => {
    const chat = key && `${key}:${opened}`;
    const same = shown.current === chat;
    shown.current = chat;
    const run = reading.current;
    if (same) {
      const off = choices.includes("");
      if (run && choices !== run.choices) reading.current = null;
      else if (run) run.added ||= off && content !== "" && content !== run.initial;
      if (key && (!reading.current || run?.added)) keepDraftMemoryOff(key, off);
      return;
    }
    reading.current = null;
    const restore = (off: boolean) => useChatRuntimeStore.getState().setDraftMemoryOff(off);
    // Off that was only shown for a read does not go along to the next chat.
    const off = choices.includes("") && (!run || run.before);
    if (!off && choices.includes("")) restore(false);
    if (!draftId || !key) return;
    // A link's text was not typed: when it opens, it takes the choice that was made.
    if (isQueryDraftId(draftId) && !linksShown.has(key)) {
      linksShown.add(key);
      if (off && draftTextWaits(key)) keepDraftMemoryOff(key, true);
    }
    const pending = pendingMemoryFiles(key);
    const filesOff = draftMemoryIsOff(key);
    if (!filesOff && !off) return;
    const textWaits = draftTextWaits(key);
    // Off until the files are read: they can be sent before this knows them.
    restore(!textWaits || filesOff);
    if (textWaits && !pending) return;
    const next = { before: !textWaits && off, choices: useChatRuntimeStore.getState().draftMemoryOff, initial: textWaits ? content : "", added: false };
    reading.current = next;
    void (pending ?? draftFiles(key)).then((files) => {
      if (reading.current !== next || useChatRuntimeStore.getState().draftMemoryOff !== next.choices) return;
      reading.current = null;
      if (next.added) return;
      const left = files.length > 0 ? filesOff : next.before;
      keepDraftMemoryOff(key, left);
      restore(left);
    });
  }, [draftId, key, content, choices, opened]);
}

/** A saved chat or Compare can send a draft that keeps its choice for a new chat, which ends the choice. */
export function useSentDraftMemoryOff(key: string | null, content: string): void {
  useEffect(() => {
    // Read first: storage has to seed the choice together with the text.
    if (!key || !draftMemoryIsOff(key) || content) return;
    let current = true;
    // Later: an answer to a question empties the box just before the draft returns to it.
    const timer = setTimeout(async () => {
      const files = await draftFiles(key);
      if (current && files.length === 0 && !draftTextWaits(key)) syncDraftMemoryOff(key, false);
    }, 0);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [key, content]);
}
