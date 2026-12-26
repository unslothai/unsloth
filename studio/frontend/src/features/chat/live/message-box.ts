// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAui } from "@assistant-ui/react";
import { useCallback } from "react";
import { useInComparePane, useInDetachedChat } from "../runtime-provider";

/** The part of a message box that is needed here. A chat's own composer has it. */
export type MessageBox = {
  getState: () => { text: string; dictation?: unknown };
  setText: (text: string) => void;
};

/** How often a page may add text. */
const ASK_EVERY_MS = 1000;

let shared: MessageBox | null = null;
const askedAt = new WeakMap<HTMLIFrameElement, number>();

/** Compare has one box for all its panes. Returns the function that takes it back. */
export function shareMessageBox(box: MessageBox): () => void {
  shared = box;
  return () => {
    if (shared === box) shared = null;
  };
}

/** Adds text after a blank line. The keyboard stays where it is, or a second Enter would send it. */
function addText(box: MessageBox | null, text: string): void {
  if (!box) return;
  const { text: written, dictation } = box.getState();
  // Dictation would write over it.
  if (dictation != null) return;
  box.setText(written.trim() ? `${written}\n\n${text}` : text);
}

/** For a drawing or page in a reply: the box of its own chat, or the one that Compare's panes share. */
export function useAddToMessageBox(): (text: string) => void {
  const aui = useAui();
  // A side chat counts as a pane, but it has a box of its own.
  const inSideChat = useInDetachedChat();
  const inCompare = useInComparePane() && !inSideChat;
  return useCallback(
    // aui.composer() inside a message is the box that edits it.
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
