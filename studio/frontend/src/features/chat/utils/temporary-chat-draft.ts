// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

let draft: { epoch: number; key: string } | undefined;

/** Not crypto.randomUUID: plain http on a LAN has none. */
export function temporaryChatDraft(epoch: number): string {
  if (draft?.epoch !== epoch) {
    draft = { epoch, key: `draft-${Date.now().toString(36)}-${Math.random().toString(36).slice(2).padEnd(8, "0")}` };
  }
  return draft.key;
}

export function takeTemporaryChatDraft(epoch: number): { temporary_chat_draft?: string } {
  if (!draft || draft.epoch !== epoch) return {};
  const { key } = draft;
  draft = undefined;
  return { temporary_chat_draft: key };
}
