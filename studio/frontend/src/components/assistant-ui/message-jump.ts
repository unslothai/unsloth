// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type FindMessageTarget = (message: HTMLElement) => HTMLElement | null;
export type JumpToMessage = (
  messageId: string,
  findTarget?: FindMessageTarget,
) => void;

/** Filled by each mounted thread's TurnNavigator, which owns the detach-aware jump. */
export const jumpListeners = new Set<JumpToMessage>();

/** Jumps the visible thread to a message, for callers outside the thread (the Files menu). */
export const requestJumpToMessage: JumpToMessage = (messageId, findTarget) => {
  for (const listener of jumpListeners) {
    listener(messageId, findTarget);
  }
};
