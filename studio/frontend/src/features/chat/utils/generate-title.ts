// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { streamChatCompletions } from "../api/chat-api";
import { buildTitleRequest, requestTitle } from "./chat-title";

function clip(input: string, maxLen: number): string {
  const text = input.replace(/\s+/g, " ").trim();
  if (text.length <= maxLen) return text;
  return text.slice(0, maxLen).trimEnd();
}

/** A chat's title from its first exchange, written by `checkpoint`; null when it cannot be had.
 * Chat names a new chat with it, and the Claw window its conversations. */
export async function generateTitleWithModel(payload: {
  checkpoint: string;
  userText: string;
  assistantText?: string;
}): Promise<string | null> {
  if (!payload.checkpoint) return null;

  const user = clip(payload.userText, 256);
  const assistant = clip(payload.assistantText ?? "", 384);
  const parts: string[] = [`User: ${user}`];
  if (assistant) {
    parts.push(`Assistant: ${assistant}`);
  }

  try {
    // Inside the try: building this encrypts a browser key over the network.
    const request = await buildTitleRequest(
      payload.checkpoint,
      parts.join("\n"),
    );
    if (!request) return null;
    return await requestTitle(request, (attempt) =>
      streamChatCompletions(attempt, new AbortController().signal),
    );
  } catch {
    return null;
  }
}
