// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isImeKey } from "./ime-key.ts";

const DOUBLE_CLICK_MS = 500;

export function isSecondClick(startedAt: number | null, now: number): boolean {
  return startedAt !== null && now - startedAt < DOUBLE_CLICK_MS;
}

interface EnterPress {
  key: string;
  shiftKey: boolean;
  repeat: boolean;
  keyCode?: number;
  nativeEvent: { isComposing: boolean };
  preventDefault: () => void;
}

export function submitsOnEnter(event: EnterPress): boolean {
  if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return false;
  if (isImeKey(event.nativeEvent)) {
    // 13: the browser would add a line break.
    if (event.keyCode !== 229) event.preventDefault();
    return false;
  }
  event.preventDefault();
  return !event.repeat;
}
