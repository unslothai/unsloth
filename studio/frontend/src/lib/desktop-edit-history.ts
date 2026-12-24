// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// WebKitGTK binds no key to Undo or Redo (its KeyBindingTranslator leaves that to the embedder), so
// Ctrl+Z did nothing in any field of the Linux app (#24232).

export type EditHistoryCommand = "undo" | "redo";

type HistoryKeyEvent = Pick<
  KeyboardEvent,
  "key" | "code" | "ctrlKey" | "altKey" | "metaKey" | "shiftKey"
>;

const TEXT_INPUT_TYPES = new Set([
  "",
  "text",
  "search",
  "url",
  "tel",
  "email",
  "password",
  "number",
]);

// The typed letter, so AZERTY's Z works; a non-Latin layout falls back to the key's position.
function isLetter(event: HistoryKeyEvent, letter: "z" | "y"): boolean {
  const key = event.key.toLowerCase();
  if (key.length === 1 && key.charCodeAt(0) < 128) return key === letter;
  return event.code === `Key${letter.toUpperCase()}`;
}

export function editHistoryCommand(
  event: HistoryKeyEvent,
): EditHistoryCommand | null {
  if (!event.ctrlKey || event.altKey || event.metaKey) return null;
  if (isLetter(event, "z")) return event.shiftKey ? "redo" : "undo";
  if (isLetter(event, "y") && !event.shiftKey) return "redo";
  return null;
}

// WebKit's undo stack is page wide: off a text field Ctrl+Z would rewind some other field.
export function isEditableTarget(target: EventTarget | null): boolean {
  const el = target as HTMLInputElement | null;
  if (!el || typeof el.tagName !== "string") return false;
  if (el.isContentEditable) return true;
  if (el.disabled || el.readOnly) return false;
  if (el.tagName === "TEXTAREA") return true;
  return (
    el.tagName === "INPUT" &&
    TEXT_INPUT_TYPES.has((el.getAttribute("type") ?? "").toLowerCase())
  );
}

function chordValue(
  command: EditHistoryCommand,
  event: HistoryKeyEvent,
): string {
  if (command === "undo") return "Mod+KeyZ";
  return event.shiftKey ? "Mod+Shift+KeyZ" : "Mod+KeyY";
}

/** Bubble phase, so a page's own handler (an editor with its own history) keeps the chord. */
export function watchDesktopEditHistory(
  target: Window,
  doc: Pick<Document, "execCommand">,
  chordTaken: (chord: string) => boolean = () => false,
): void {
  target.addEventListener("keydown", (event) => {
    if (event.defaultPrevented || event.isComposing) return;
    const command = editHistoryCommand(event);
    if (!command || !isEditableTarget(event.target)) return;
    if (chordTaken(chordValue(command, event))) return;
    event.preventDefault();
    doc.execCommand(command);
  });
}
