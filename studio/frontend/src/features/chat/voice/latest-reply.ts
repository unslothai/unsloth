// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { stripAudioPlayerTags } from "../utils/audio-player-tag.ts";

export interface ReplyMessage {
  role: string;
  content: readonly { type: string; text?: string }[];
  status?: { type: string };
}

export function latestReplyText(messages: readonly ReplyMessage[]): string {
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i];
    if (msg.role === "user") return "";
    if (msg.role !== "assistant") continue;
    // A model that speaks its own reply stores the clip as a text part of base64.
    return stripAudioPlayerTags(
      msg.content.map((part) => (part.type === "text" ? (part.text ?? "") : "")).join(""),
    );
  }
  return "";
}

/** What a continued reply adds to `spoken`; the whole text when it does not start with it. */
export function replyAfter(text: string, spoken: string): string {
  return text.startsWith(spoken) ? text.slice(spoken.length) : text;
}

/** The store's run ends before the thread state shows the last tokens, by a whole reply on a fast model. */
export function latestReplySettled(messages: readonly ReplyMessage[]): boolean {
  const last = messages.at(-1);
  return last?.role === "assistant" && last.status?.type !== "running";
}
