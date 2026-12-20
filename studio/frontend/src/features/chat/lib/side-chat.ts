// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type MessageLike = { role: string; content: readonly unknown[] };
type ChatMessage = { role: "user" | "assistant"; content: string };

/** The newest turns of the main chat that fit; the server fits the rest to the loaded context. */
export const SIDE_CHAT_HISTORY_CHARS = 48_000;

function messageText(message: MessageLike): string {
  return message.content
    .map((part) => {
      const { type, text } = (part ?? {}) as { type?: string; text?: unknown };
      return type === "text" && typeof text === "string" ? text : "";
    })
    .filter(Boolean)
    .join("\n\n")
    .trim();
}

/** Text only: tool calls, images and files stay in the main chat. */
export function sideChatHistory(
  messages: readonly MessageLike[],
  budget = SIDE_CHAT_HISTORY_CHARS,
): ChatMessage[] {
  const kept: ChatMessage[] = [];
  let used = 0;
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index];
    if (message.role !== "user" && message.role !== "assistant") continue;
    const text = messageText(message);
    if (!text) continue;
    if (used + text.length > budget) break;
    used += text.length;
    const next = kept[0];
    // Strict chat templates want user and assistant to alternate.
    if (next?.role === message.role)
      next.content = `${text}\n\n${next.content}`;
    else kept.unshift({ role: message.role, content: text });
  }
  // ...and the first turn after the system prompt to be the user's.
  while (kept[0]?.role === "assistant") kept.shift();
  return kept;
}
