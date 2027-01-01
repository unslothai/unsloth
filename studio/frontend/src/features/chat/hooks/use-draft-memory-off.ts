// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { composerDraftKey, draftMemoryIsOff, draftTextWaits, isQueryDraftId, keepDraftMemoryOff, latestDraft, pendingMemoryFiles } from "../utils/composer-draft";
import { draftFiles, draftFilesRead } from "../utils/draft-files";

const linksShown = new Set<string>();
const slotsShown = new Set<{ key: string }>();

type Reading = { before: boolean; choices: readonly string[]; initial: string; attachments: string; adopted?: string; added: boolean };

function syncDraftMemoryOff(key: string, off: boolean): void {
  keepDraftMemoryOff(key, off);
  if ([...slotsShown].some((slot) => slot.key === key)) useChatRuntimeStore.getState().setDraftMemoryOff(off);
}

export function returnDraftMemoryOff(key: string): void {
  syncDraftMemoryOff(key, true);
}

export function useFilesDraftMemoryOff(key: string | null, hasFiles: boolean): void {
  const slot = useRef(key);
  const cameOff = useRef(false);
  useEffect(() => {
    if (key && cameOff.current && hasFiles) returnDraftMemoryOff(key);
    cameOff.current = slot.current !== null && slot.current !== key && hasFiles && draftMemoryIsOff(slot.current);
    slot.current = key;
  });
}

export function useDraftMemoryOff(draftId: string | null, shareDraft: boolean, text: string, attachments: string): void {
  const choices = useChatRuntimeStore((s) => s.draftMemoryOff);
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
  useEffect(() => {
    const chat = key && `${key}:${opened}`;
    const same = shown.current === chat;
    shown.current = chat;
    const run = reading.current;
    if (same) {
      const off = choices.includes("");
      if (run && choices !== run.choices) reading.current = null;
      else if (run && off && key) {
        const typed = text !== "" && text !== run.initial && text !== run.adopted;
        // Imported chips cannot appear until the shared files have been read.
        const attached = attachments !== "" && attachments !== run.attachments &&
          (run.adopted === undefined || !draftFilesRead(key));
        run.added ||= typed || attached;
      }
      if (key && (!reading.current || run?.added)) keepDraftMemoryOff(key, off);
      return;
    }
    reading.current = null;
    const restore = (off: boolean) => useChatRuntimeStore.getState().setDraftMemoryOff(off);
    const off = choices.includes("") && (!run || run.before);
    if (!off && choices.includes("")) restore(false);
    if (!draftId || !key) return;
    if (isQueryDraftId(draftId) && !linksShown.has(key)) {
      linksShown.add(key);
      if (off && draftTextWaits(key)) keepDraftMemoryOff(key, true);
    }
    const pending = pendingMemoryFiles(key);
    const filesOff = draftMemoryIsOff(key);
    if (!filesOff && !off) return;
    const textWaits = draftTextWaits(key);
    // Off until files are read.
    restore(!textWaits || filesOff);
    if (textWaits && !pending) return;
    const next = {
      before: !textWaits && off,
      choices: useChatRuntimeStore.getState().draftMemoryOff,
      initial: textWaits ? text : "",
      attachments: textWaits ? attachments : "",
      adopted: pending ? latestDraft(key) : undefined,
      added: false,
    };
    reading.current = next;
    void (pending ?? draftFiles(key)).then((files) => {
      if (reading.current !== next || useChatRuntimeStore.getState().draftMemoryOff !== next.choices) return;
      reading.current = null;
      if (next.added) return;
      const left = files.length > 0 ? filesOff : next.before;
      keepDraftMemoryOff(key, left);
      restore(left);
    });
  }, [draftId, key, text, attachments, choices, opened]);
}

export function useSentDraftMemoryOff(key: string | null, content: string): void {
  useEffect(() => {
    // Storage must seed choice and text together.
    if (!key || !draftMemoryIsOff(key) || content) return;
    let current = true;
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
