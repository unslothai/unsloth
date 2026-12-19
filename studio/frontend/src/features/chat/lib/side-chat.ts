// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type SideTurn = {
  id: string;
  question: string;
  answer: string;
  error?: string;
};

type MessageLike = { role: string; content: readonly unknown[] };
type ChatMessage = { role: "system" | "user" | "assistant"; content: string };

/** The newest turns of the main chat that fit; the server fits the rest to the loaded context. */
export const SIDE_CHAT_HISTORY_CHARS = 48_000;

export const SIDE_CHAT_SYSTEM =
  "The user is asking a side question about the conversation so far. Answer it directly and " +
  "briefly. Do not continue or redo the main task, and do not call tools.";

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

export function sideChatMessages(
  history: readonly ChatMessage[],
  turns: readonly SideTurn[],
  question: string,
): ChatMessage[] {
  const earlier = turns.flatMap((turn): ChatMessage[] =>
    turn.answer
      ? [
          { role: "user", content: turn.question },
          { role: "assistant", content: turn.answer },
        ]
      : [],
  );
  const turnsList: ChatMessage[] = [];
  for (const message of [
    ...history,
    ...earlier,
    { role: "user" as const, content: question },
  ]) {
    const last = turnsList.at(-1);
    if (last?.role === message.role)
      last.content = `${last.content}\n\n${message.content}`;
    else turnsList.push({ ...message });
  }
  return [{ role: "system", content: SIDE_CHAT_SYSTEM }, ...turnsList];
}

type Target = {
  local: boolean;
  model: string;
  fields: Record<string, unknown>;
};

/** Tools stay off either way; a provider is sent no tool_choice, which some reject without tools. */
export function sideChatBody(messages: ChatMessage[], target: Target) {
  return {
    model: target.model,
    messages,
    stream: true as const,
    ...target.fields,
    // --enable-tools overrides enable_tools, so a local request withdraws the catalog too.
    enable_tools: false,
    ...(target.local
      ? {
          enable_thinking: false,
          tool_choice: "none" as const,
          enabled_tools: [],
        }
      : {}),
  };
}

/** A provider's reasoning can arrive inline; only the answer is shown and brought back. */
export function visibleAnswer(text: string): string {
  return text.replace(/<think>[\s\S]*?(<\/think>|$)/gi, "").trimStart();
}

export const MAX_SAVED_SIDE_CHATS = 20;
export const MAX_SAVED_SIDE_TURNS = 30;
const MAX_SAVED_TEXT = 20_000;

const savedText = (value: unknown) =>
  typeof value === "string" ? value.slice(0, MAX_SAVED_TEXT) : null;

/** The newest chats' newest turns, as text; a turn still streaming is saved as far as it got. */
export function serializeSideChats(
  turns: Readonly<Record<string, readonly SideTurn[]>>,
): string {
  const kept = Object.entries(turns)
    .filter(([, list]) => list.length > 0)
    .slice(-MAX_SAVED_SIDE_CHATS)
    .map(([chat, list]) => [
      chat,
      list.slice(-MAX_SAVED_SIDE_TURNS).map((turn) => ({
        id: turn.id,
        question: turn.question.slice(0, MAX_SAVED_TEXT),
        answer: turn.answer.slice(0, MAX_SAVED_TEXT),
        ...(turn.error ? { error: turn.error.slice(0, 500) } : {}),
      })),
    ]);
  return JSON.stringify(Object.fromEntries(kept));
}

export function parseSideChats(raw: string | null): Record<string, SideTurn[]> {
  if (!raw) return {};
  try {
    const saved = JSON.parse(raw) as unknown;
    if (!saved || typeof saved !== "object" || Array.isArray(saved)) return {};
    const chats: Record<string, SideTurn[]> = {};
    for (const [chat, list] of Object.entries(saved).slice(
      -MAX_SAVED_SIDE_CHATS,
    )) {
      if (!Array.isArray(list)) continue;
      const turns = list
        .slice(-MAX_SAVED_SIDE_TURNS)
        .flatMap((item): SideTurn[] => {
          const { id, question, answer, error } = (item ?? {}) as Record<
            string,
            unknown
          >;
          const text = savedText(question);
          if (typeof id !== "string" || !text) return [];
          const failure = savedText(error);
          return [
            {
              id,
              question: text,
              answer: savedText(answer) ?? "",
              ...(failure ? { error: failure } : {}),
            },
          ];
        });
      if (turns.length > 0) chats[chat] = turns;
    }
    return chats;
  } catch {
    return {};
  }
}
