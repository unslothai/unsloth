// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type EditHistoryCommand, editHistoryCommand } from "../../../lib/desktop-edit-history.ts";

type PasteCard = { attached: () => boolean; restore: () => void; remove: () => void };
export type ShownPaste = { before: string; after: string; undone: boolean; card: PasteCard };

const MAX_UNDONE_PASTES = 10;
const GROW_MS = 500;
const watched = new WeakMap<HTMLTextAreaElement, ShownPaste[]>();

/** Null leaves the key to the browser. */
export function stepShownPaste(
  pastes: readonly ShownPaste[],
  command: EditHistoryCommand | null,
  value: string,
): string | null {
  const newestFirst = [...pastes].reverse();
  const paste =
    command === "undo"
      ? newestFirst.find(({ undone, after }) => !undone && value === after)
      : command === "redo"
        ? newestFirst.find(({ undone, before, card }) => undone && value === before && card.attached())
        : undefined;
  if (!paste) return null;
  paste.undone = command === "undo";
  if (paste.undone) paste.card.restore();
  else paste.card.remove();
  return paste.undone ? paste.before : paste.after;
}

export function dropRedo(pastes: ShownPaste[]): void {
  pastes.splice(0, pastes.length, ...pastes.filter(({ undone }) => !undone));
}

export function recordShownPaste(pastes: ShownPaste[], paste: ShownPaste): void {
  dropRedo(pastes);
  pastes.push(paste);
  if (pastes.length > MAX_UNDONE_PASTES) pastes.shift();
}

export function showPasteInBox(
  input: HTMLTextAreaElement,
  text: string,
  setText: (next: string) => void,
  card: PasteCard,
): void {
  const write = (next: string) => {
    setText(next);
    input.focus();
    requestAnimationFrame(() => input.setSelectionRange(next.length, next.length));
    // The box takes a few frames to grow, and its scroll position is lost meanwhile.
    const grown = new ResizeObserver(() => {
      input.scrollTop = input.scrollHeight;
    });
    grown.observe(input);
    setTimeout(() => grown.disconnect(), GROW_MS);
  };
  const before = input.value;
  // As a textarea reads its line ends back.
  const after = `${before.trim() ? `${before}\n\n` : ""}${text.replace(/\r\n?/g, "\n")}`;
  write(after);
  const paste = { before, after, undone: false, card };
  const known = watched.get(input);
  if (known) {
    recordShownPaste(known, paste);
    return;
  }
  const pastes: ShownPaste[] = [paste];
  watched.set(input, pastes);
  // Not fired by our own writes, only by the user's edits.
  input.addEventListener("input", () => dropRedo(pastes));
  // Not execCommand's undo: WebKit joins it to the typing before, and long text takes Chromium seconds.
  input.addEventListener("keydown", (event) => {
    const { key, code, altKey, shiftKey } = event;
    const command = editHistoryCommand({ key, code, altKey, shiftKey, ctrlKey: event.ctrlKey || event.metaKey, metaKey: false });
    const next = stepShownPaste(pastes, command, input.value);
    if (next === null) return;
    event.preventDefault();
    write(next);
  });
}
