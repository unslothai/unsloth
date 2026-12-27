// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

let key: string | null = null;

/** Stands for a temporary chat before its first message. Not crypto.randomUUID: plain http on a LAN has none. */
export function temporaryChatDraft(): string {
  key ??= `draft-${Date.now().toString(36)}-${Math.random().toString(36).slice(2).padEnd(8, "0")}`;
  return key;
}

/** For the message that starts the chat; the next new chat gets a key of its own. */
export function takeTemporaryChatDraft(): { temporary_chat_draft?: string } {
  const taken = key;
  key = null;
  return taken ? { temporary_chat_draft: taken } : {};
}
