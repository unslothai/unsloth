// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type EditHistoryCommand, isEditableTarget } from "./desktop-edit-history.ts";

export type EditCommand = EditHistoryCommand | "cut" | "copy" | "paste" | "delete" | "selectAll";

/** Where the user was typing or selecting before a menu took the focus. */
export type EditTarget = {
  element: HTMLElement | null;
  editable: boolean;
  selected: boolean;
  range: Range | null;
};

const isTextControl = (
  element: Element | null,
): element is HTMLInputElement | HTMLTextAreaElement =>
  element instanceof HTMLInputElement || element instanceof HTMLTextAreaElement;

export function captureEditTarget(active: Element | null = document.activeElement): EditTarget {
  const element = active instanceof HTMLElement && active !== document.body ? active : null;
  const editable = isEditableTarget(element);
  if (isTextControl(element)) {
    // Null on types without a caret, such as number.
    const { selectionStart, selectionEnd } = element;
    return { element, editable, selected: selectionStart !== selectionEnd, range: null };
  }
  const selection = window.getSelection();
  const range = selection?.rangeCount ? selection.getRangeAt(0).cloneRange() : null;
  return { element, editable, selected: range !== null && !range.collapsed, range };
}

/** Text controls keep their own selection; anything else needs its range put back. */
export function restoreEditTarget({ element, range }: EditTarget): void {
  if (element?.isConnected) element.focus({ preventScroll: true });
  if (!range?.startContainer.isConnected) return;
  const selection = window.getSelection();
  selection?.removeAllRanges();
  selection?.addRange(range);
}

export function canEdit(command: EditCommand, { editable, selected }: EditTarget): boolean {
  if (command === "selectAll") return true;
  if (command === "copy") return selected;
  if (command === "cut" || command === "delete") return editable && selected;
  return editable;
}

const HISTORY_KEYS = {
  undo: { key: "z", code: "KeyZ" },
  redo: { key: "y", code: "KeyY" },
} as const;

/** `chordTaken`: the user gave that chord to a shortcut, so pressing it would run that instead. */
export function runEditCommand(
  command: EditCommand,
  chordTaken: (chord: string) => boolean = () => false,
): void {
  if (command === "paste") {
    // Only the shell may paste; it raises a real paste event, images and files included.
    void import("@tauri-apps/api/core")
      .then(({ invoke }) => invoke("paste_into_main_window"))
      .catch((error: unknown) => console.error("Could not paste", error));
    return;
  }
  if (command === "undo" || command === "redo") {
    const keys = HISTORY_KEYS[command];
    // Editors with their own history listen for the keys.
    const press = new KeyboardEvent("keydown", {
      ...keys,
      ctrlKey: true,
      bubbles: true,
      cancelable: true,
    });
    if (!chordTaken(`Mod+${keys.code}`) && document.activeElement?.dispatchEvent(press) === false)
      return;
  }
  document.execCommand(command);
}
