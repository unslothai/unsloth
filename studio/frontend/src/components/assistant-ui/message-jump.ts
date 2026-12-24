// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type FindMessageTarget = (message: HTMLElement) => HTMLElement | null;
export type JumpToMessage = (
  messageId: string,
  findTarget?: FindMessageTarget,
) => void;

export function messageJumpInset(viewport: HTMLElement, withinMessage: boolean): number {
  const padding = Number.parseFloat(getComputedStyle(viewport).paddingTop) || 0;
  if (!withinMessage) return padding;

  // The file's first line should be readable below this pane's header fade.
  const host = viewport.closest("[data-thread-scroll-host]");
  const fade = Array.from(host?.children ?? []).find((child) =>
    child.matches(".chat-header-fade, .compare-pane-fade"),
  );
  if (!fade) return padding;
  return Math.max(
    padding,
    fade.getBoundingClientRect().bottom - viewport.getBoundingClientRect().top,
  );
}

/** Filled by each mounted thread's TurnNavigator, which owns the detach-aware jump. */
export const jumpListeners = new Set<JumpToMessage>();

/** Jumps the visible thread to a message, for callers outside the thread (the Files menu). */
export const requestJumpToMessage: JumpToMessage = (messageId, findTarget) => {
  for (const listener of jumpListeners) {
    listener(messageId, findTarget);
  }
};
