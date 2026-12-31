// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const DOUBLE_CLICK_MS = 500;

export function isSecondClick(startedAt: number | null, now: number): boolean {
  return startedAt !== null && now - startedAt < DOUBLE_CLICK_MS;
}

interface EnterPress {
  key: string;
  shiftKey: boolean;
  repeat: boolean;
  nativeEvent: { isComposing: boolean };
  preventDefault: () => void;
}

/** Enter in a box that submits with it. A held key repeats: that adds no line and submits nothing. */
export function submitsOnEnter(event: EnterPress): boolean {
  if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return false;
  event.preventDefault();
  return !event.repeat;
}
