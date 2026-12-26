// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useChatPreferencesStore } from "../stores/chat-preferences-store";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";

export function newChatsStartTemporary(): boolean {
  return useChatPreferencesStore.getState().temporaryChatByDefault;
}

export function applyTemporaryChatDefault(): void {
  if (newChatsStartTemporary()) useChatRuntimeStore.getState().setIncognito(true);
}

/** Run before first render. */
export function applyTemporaryChatDefaultAtLaunch(search: string): void {
  const params = new URLSearchParams(search);
  if (["thread", "compare", "project"].some((key) => params.has(key))) return;
  applyTemporaryChatDefault();
}
