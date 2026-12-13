// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MAX_ASSISTANT_STARTERS, MAX_STARTER_CHARS } from "./draft.ts";

export interface AssistantDraft {
  name: string;
  emoji: string;
  summary: string;
  instructions: string;
  greeting: string;
  starters: string[];
}

export const DRAFT_SYSTEM_PROMPT =
  "You design task assistants for a chat app, such as a teacher, a budget coach or a code reviewer. " +
  "Given the user's idea, reply with only one JSON object and nothing else, with these keys:\n" +
  '"name": 1 to 3 words; "emoji": one emoji; "summary": one sentence under 100 characters for the assistant\'s card; ' +
  '"instructions": 120 to 250 words written to the assistant ("You are ..."), ending with a "How you work:" list of ' +
  "4 to 6 short bullet points; for medical, legal or financial topics add one line saying it is not a professional and " +
  'when to see one; "greeting": the assistant\'s first message, one or two sentences, addressing the user as {{user}}; ' +
  '"starters": 4 short example requests a user might send.';

const text = (value: unknown, limit = 20_000) => (typeof value === "string" ? value.trim().slice(0, limit) : "");

/** The draft in a model's reply: the outermost JSON object, thinking and code fences ignored. */
export function parseAssistantDraft(reply: string): AssistantDraft | null {
  const body = reply.replace(/<think>[\s\S]*?<\/think>/gi, "");
  const start = body.indexOf("{");
  const end = body.lastIndexOf("}");
  if (start < 0 || end <= start) return null;
  let raw: unknown;
  try {
    raw = JSON.parse(body.slice(start, end + 1));
  } catch {
    return null;
  }
  if (!raw || typeof raw !== "object") return null;
  const value = raw as Record<string, unknown>;
  const draft: AssistantDraft = {
    name: text(value.name, 200),
    emoji: [...text(value.emoji, 64)].slice(0, 8).join(""),
    summary: text(value.summary, 300),
    instructions: text(value.instructions),
    greeting: text(value.greeting),
    starters: (Array.isArray(value.starters) ? value.starters : [])
      .map((s) => text(s, MAX_STARTER_CHARS))
      .filter(Boolean)
      .slice(0, MAX_ASSISTANT_STARTERS),
  };
  return draft.instructions ? draft : null;
}

/** Asks the loaded model for a first draft of an assistant, for the user to edit before saving. */
export async function draftAssistant(idea: string, loaded: string, signal?: AbortSignal): Promise<AssistantDraft> {
  // Late, so the parser above loads in node tests without the app's path aliases.
  const [{ completeChat }, { useChatRuntimeStore }, { servedCheckpoint }, { localSamplingFields }, { getLocale, translate }] =
    await Promise.all([
      import("@/features/chat/api/chat-api"),
      import("@/features/chat/stores/chat-runtime-store"),
      import("@/features/hub/lib/model-identity"),
      import("@/features/chat/utils/local-request-fields"),
      import("@/i18n"),
    ]);
  const failure = translate("characters.assistants.draftFailed", undefined, getLocale());
  const state = useChatRuntimeStore.getState();
  const reply = await completeChat(
    {
      // The store's pick when Chat set one; else the id the server reported as loaded.
      model: state.params.checkpoint
        ? servedCheckpoint(state.loadedModels, state.params.checkpoint, state.activeGgufVariant)
        : loaded,
      messages: [
        { role: "system", content: DRAFT_SYSTEM_PROMPT },
        { role: "user", content: idea },
      ],
      max_tokens: 1200,
      ...localSamplingFields(state.params),
      enable_thinking: false,
      enable_tools: false,
      tool_choice: "none",
      enabled_tools: [],
    },
    { signal, failure },
  );
  const draft = parseAssistantDraft(reply);
  if (!draft) throw new Error(failure);
  return draft;
}
