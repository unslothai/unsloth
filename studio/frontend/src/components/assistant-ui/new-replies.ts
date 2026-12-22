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

export interface ReadMark {
  readonly threadId: string;
  readonly at: number;
  readonly lastIndex: number;
  readonly lastId: string | undefined;
  readonly lastAnswers: number;
}

export function answerStarts(message: ReplyMessage): number[] {
  const starts: number[] = [];
  let inAnswer = false;
  message.content.forEach((part, index) => {
    if (part.type === "reasoning" || part.type === "tool-call") {
      inAnswer = false;
      if (part.toolName === ASK_USER_TOOL_NAME && part.result !== undefined) {
        starts.push(index);
      }
    } else if (
      !inAnswer &&
      (part.type === "image" ||
        (part.type === "text" && /\S/.test(part.text ?? "")))
    ) {
      inAnswer = true;
      starts.push(index);
    }
  });
  if (
    starts.length === 0 &&
    message.content.length > 0 &&
    message.status?.type === "complete"
  ) {
    starts.push(message.content.length - 1);
  }
  return starts;
}

export function markRead(
  threadId: string,
  messages: readonly ReplyMessage[],
  at = Date.now(),
): ReadMark {
  const last = messages.at(-1);
  return {
    threadId,
    at,
    lastIndex: messages.length - 1,
    lastId: last?.id,
    lastAnswers: last?.role === "assistant" ? answerStarts(last).length : 0,
  };
}

export function newReplies(
  mark: ReadMark,
  messages: readonly ReplyMessage[],
): number[] {
  const found: number[] = [];
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    // By index too: continuing a cut reply replaces it under a new id.
    const marked = message.id === mark.lastId || i === mark.lastIndex;
    // Older than the mark: a branch switch, not a new reply.
    if (!marked && (message.createdAt?.getTime() ?? 0) < mark.at) break;
    if (
      message.role === "assistant" &&
      answerStarts(message).length > (marked ? mark.lastAnswers : 0)
    ) {
      found.push(i);
    }
    if (marked) break;
  }
  return found;
}
