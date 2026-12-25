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
    // A reply the model spoke itself holds the clip as base64 text.
    return stripAudioPlayerTags(
      msg.content.map((part) => (part.type === "text" ? (part.text ?? "") : "")).join(""),
    );
  }
  return "";
}

/** Reopens a code block that `spoken` was cut inside, or its rest is read out and the prose after it dropped. */
export function reopenedFence(spoken: string): string {
  return spoken.split("```").length % 2 === 0 ? "```\n" : "";
}

/** `text` without the `spoken` part it continues. */
export function replyAfter(text: string, spoken: string): string {
  if (!spoken || !text.startsWith(spoken)) return text;
  const added = text.slice(spoken.length);
  return added && reopenedFence(spoken) + added;
}

/** The store's run ends before the thread state shows the last tokens, by a whole reply on a fast model. */
export function latestReplySettled(messages: readonly ReplyMessage[]): boolean {
  const last = messages.at(-1);
  return last?.role === "assistant" && last.status?.type !== "running";
}
