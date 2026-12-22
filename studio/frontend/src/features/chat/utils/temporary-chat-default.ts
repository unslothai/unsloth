// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useChatPreferencesStore } from "../stores/chat-preferences-store";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";

/** Chats started in a project or a sidebar section are always saved, so those paths never ask. */
export function newChatsStartTemporary(): boolean {
  return useChatPreferencesStore.getState().temporaryChatByDefault;
}

/** For a move to a blank chat that is not a New chat click, e.g. after deleting the open one. */
export function applyTemporaryChatDefault(): void {
  if (newChatsStartTemporary()) useChatRuntimeStore.getState().setIncognito(true);
}

/** Before the first render, so the launch chat is never briefly a saved one. */
export function applyTemporaryChatDefaultAtLaunch(search: string): void {
  const params = new URLSearchParams(search);
  if (["thread", "compare", "project"].some((key) => params.has(key))) return;
  applyTemporaryChatDefault();
}
