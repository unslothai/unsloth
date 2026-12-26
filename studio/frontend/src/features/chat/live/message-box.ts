// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAui } from "@assistant-ui/react";
import { useCallback } from "react";
import { useInComparePane, useInDetachedChat } from "../runtime-provider";

export type MessageBox = {
  getState: () => { text: string; dictation?: unknown };
  setText: (text: string) => void;
};

const ASK_EVERY_MS = 1000;

let shared: MessageBox | null = null;
const askedAt = new WeakMap<HTMLIFrameElement, number>();

export function shareMessageBox(box: MessageBox): () => void {
  shared = box;
  return () => {
    if (shared === box) shared = null;
  };
}

function addText(box: MessageBox | null, text: string): void {
  if (!box) return;
  const { text: written, dictation } = box.getState();
  if (dictation != null || written === text || written.endsWith(`\n\n${text}`)) return;
  box.setText(written.trim() ? `${written}\n\n${text}` : text);
}

export function useAddToMessageBox(): (text: string) => void {
  const aui = useAui();
  const inSideChat = useInDetachedChat();
  const inCompare = useInComparePane() && !inSideChat;
  return useCallback(
    (text) => addText(inCompare ? shared : aui.thread().composer(), text),
    [aui, inCompare],
  );
}

/** Whether the reader just clicked or pressed a key in this page. The page's own word doesn't count. */
export function mayAsk(frame: HTMLIFrameElement | null): boolean {
  if (!frame || document.activeElement !== frame || !navigator.userActivation?.isActive) return false;
  const now = performance.now();
  if (now - (askedAt.get(frame) ?? -ASK_EVERY_MS) < ASK_EVERY_MS) return false;
  askedAt.set(frame, now);
  return true;
}
