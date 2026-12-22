// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ASK_USER_TOOL_NAME } from "../../features/chat/utils/ask-user.ts";

interface ReplyMessage {
  readonly id: string;
  readonly role: string;
  readonly createdAt?: Date;
  readonly status?: { readonly type: string };
  readonly content: readonly {
    readonly type: string;
    readonly text?: string;
    readonly toolName?: string;
    readonly result?: unknown;
  }[];
}

/** Where the conversation ended when the reader left the bottom. */
export interface ReadMark {
  readonly threadId: string;
  readonly at: number;
  readonly lastId: string | undefined;
  readonly lastAnswers: number;
}

/** Stretches of answer in a reply: thinking and tool steps are not answers, they only separate them. */
export function answerCount(message: ReplyMessage): number {
  let answers = 0;
  let inAnswer = false;
  for (const part of message.content) {
    if (part.type === "reasoning" || part.type === "tool-call") {
      inAnswer = false;
      if (part.toolName === ASK_USER_TOOL_NAME && part.result !== undefined)
        answers += 1;
    } else if (
      !inAnswer &&
      (part.type === "image" ||
        (part.type === "text" && /\S/.test(part.text ?? "")))
    ) {
      inAnswer = true;
      answers += 1;
    }
  }
  // A finished reply that is only a tool's output, such as a generated image, is still a reply.
  if (
    answers === 0 &&
    message.content.length > 0 &&
    message.status?.type === "complete"
  )
    return 1;
  return answers;
}

export function markRead(
  threadId: string,
  messages: readonly ReplyMessage[],
  now = Date.now(),
): ReadMark {
  const last = messages.at(-1);
  return {
    threadId,
    at: now,
    lastId: last?.id,
    lastAnswers: last?.role === "assistant" ? answerCount(last) : 0,
  };
}

/** Replies with an answer that began after the mark. Runs per streamed token, so it stops at the marked message. */
export function newReplyCount(
  mark: ReadMark,
  messages: readonly ReplyMessage[],
): number {
  let count = 0;
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    const marked = message.id === mark.lastId;
    // An older message past the mark came from switching branches, not from the model.
    if (!marked && (message.createdAt?.getTime() ?? 0) < mark.at) break;
    if (
      message.role === "assistant" &&
      answerCount(message) > (marked ? mark.lastAnswers : 0)
    )
      count += 1;
    if (marked) break;
  }
  return count;
}
