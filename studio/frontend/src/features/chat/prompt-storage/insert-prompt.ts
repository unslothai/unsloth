// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { insertAtCaret } from "../utils/rich-paste";

export function insertSavedPrompt(
  input: HTMLTextAreaElement | null,
  text: string,
  setText: (next: string) => void,
): void {
  if (!input?.value) {
    setText(text);
    return;
  }
  // Let the menu or dialog free focus.
  requestAnimationFrame(() => {
    const fallback = insertSavedPromptAtCaret(input, text);
    if (fallback !== undefined) {
      setText(fallback);
    }
  });
}

// A native edit fires input. Only the fallback needs an explicit state update.
export function insertSavedPromptAtCaret(
  input: HTMLTextAreaElement,
  text: string,
): string | undefined {
  const { selectionStart, selectionEnd, value } = input;
  const before = value.slice(0, selectionStart);
  const after = value.slice(selectionEnd);
  const gap = (side: string, newlines: RegExp) =>
    side ? "\n".repeat(2 - Math.min(2, side.match(newlines)![0].length)) : "";
  const insert = gap(before, /\n*$/) + text + gap(after, /^\n*/);
  let fallback: string | undefined;
  insertAtCaret(input, insert, (next, caret) => {
    fallback = next;
    requestAnimationFrame(() => input.setSelectionRange(caret, caret));
  });
  return fallback;
}
