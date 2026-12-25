// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Pure helpers for /rewind: no runtime imports, so the node tests load this file directly. */

export type RewindMode = "both" | "conversation" | "files";

export interface RewindResult {
  has_changes: boolean;
  restored: string[];
  deleted: string[];
  recreated: string[];
  conflicts: string[];
  untracked: string[];
  errors: string[];
  undo_turn_id: string | null;
}

interface BranchMessage {
  readonly id: string;
  readonly role: string;
  readonly content?: unknown;
}

const REWIND_COMMAND = "/rewind";
const PREVIEW_MAX_CHARS = 80;
// A cut by UTF-16 units can keep the first half of an emoji.
const TRAILING_HIGH_SURROGATE = /[\uD800-\uDBFF]$/;

export function isRewindCommand(text: string): boolean {
  return text.trim().toLowerCase() === REWIND_COMMAND;
}

/** User messages under the chosen one on versions that are not on screen, such as before an edit. */
export function collectHiddenTurnIds(
  branch: readonly BranchMessage[],
  userMessageId: string,
  versions: readonly { message: BranchMessage; parentId: string | null }[],
): string[] {
  const shown = new Set(branch.map((message) => message.id));
  const under = new Set([userMessageId]);
  const hidden: string[] = [];
  // Parents come before their children.
  for (const { message, parentId } of versions) {
    if (parentId === null || !under.has(parentId)) continue;
    under.add(message.id);
    if (message.role === "user" && !shown.has(message.id)) hidden.push(message.id);
  }
  return hidden;
}

export function collectRewindTurnIds(
  branch: readonly BranchMessage[],
  userMessageId: string,
): string[] {
  const start = branch.findIndex((message) => message.id === userMessageId);
  if (start < 0 || branch[start].role !== "user") return [];
  return branch
    .slice(start)
    .filter((message) => message.role === "user")
    .map((message) => message.id);
}

export function userMessageIdRequestField(
  userMessageId: string | undefined,
): { user_message_id?: string } {
  return userMessageId ? { user_message_id: userMessageId } : {};
}

function messageText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) =>
      part && typeof part === "object" && (part as { type?: unknown }).type === "text"
        ? String((part as { text?: unknown }).text ?? "")
        : "",
    )
    .join(" ");
}

export function userPromptText(content: unknown): string {
  return messageText(content).replace(/\s+/g, " ").trim();
}

export function userPromptPreview(singleLineText: string): string {
  const cut = singleLineText.slice(0, PREVIEW_MAX_CHARS - 1);
  return singleLineText.length > PREVIEW_MAX_CHARS
    ? `${cut.replace(TRAILING_HIGH_SURROGATE, "").trimEnd()}…`
    : singleLineText;
}

/** An empty preview is attachment-only. */
export function rewindPickerEntries(
  branch: readonly BranchMessage[],
): { id: string; preview: string; text: string }[] {
  return branch
    .filter((message) => message.role === "user")
    .map((message) => {
      const line = userPromptText(message.content);
      return {
        id: message.id,
        text: line,
        preview: userPromptPreview(line),
      };
    })
    .reverse();
}

export function defaultRewindMode(hasChanges: boolean): RewindMode {
  return hasChanges ? "both" : "conversation";
}

export function rewindTouchesFiles(mode: RewindMode): boolean {
  return mode !== "conversation";
}

export function rewindTouchesConversation(mode: RewindMode): boolean {
  return mode !== "files";
}

export function rewindChangedCount(result: RewindResult): number {
  return (
    result.restored.length + result.deleted.length + result.recreated.length
  );
}

export function rewindSkippedCount(result: RewindResult): number {
  return result.conflicts.length + result.untracked.length;
}
