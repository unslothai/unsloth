// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A Benchmarks chat-session turn is built by chat's own builders: the system prompt and history replay,
// the tool, MCP and RAG flags and the reasoning fields chat would send for a local model. It goes to
// /v1/chat/completions with chat's event channel, so the backend runs its own prompt injection and
// tool loop. No thread id is sent, so nothing lands in chat's history, memory or search.

import type { ThreadMessage } from "@assistant-ui/react";
import {
  type CarriedPart,
  appendRecoveredDelta,
  createGenerationToolRecovery,
  requestParsesThinkTags,
  restoreCarriedPartsFromRaw,
  useChatRuntimeStore,
} from "@/features/chat";
import { modelReadsSamplingSeed } from "@/features/chat/types/runtime";
import { type ChatFeatures, SESSION_THREADS, sessionRequestBody, withSessionPermissions } from "../lib/bench-math";

export function userMessage(id: string, text: string): ThreadMessage {
  return {
    id,
    role: "user",
    createdAt: new Date(0),
    content: [{ type: "text", text }],
    attachments: [],
    metadata: { custom: {} },
  } as unknown as ThreadMessage;
}

export function assistantMessage(id: string, content: readonly unknown[]): ThreadMessage {
  return {
    id,
    role: "assistant",
    createdAt: new Date(0),
    status: { type: "complete", reason: "stop" },
    metadata: { custom: {} },
    content,
  } as unknown as ThreadMessage;
}

let replies = 0;

/** Folds a reply's stream into the message parts chat saves, with chat's own code for rebuilding a
 *  reply from its events: tool calls, results, thinking and text come out as chat would replay them. */
export function createReplyRecorder(fields: Record<string, unknown> = {}) {
  const carried: CarriedPart[] = [];
  const tools = createGenerationToolRecovery(carried, `bench-${++replies}`);
  let reply = {
    raw: "",
    reasoningOpen: false,
    parseThink: requestParsesThinkTags(fields),
    splitReasoningSeen: false,
  };
  let seq = 0;
  return {
    add(chunk: Record<string, unknown>): void {
      tools.apply(chunk, reply.raw.length, ++seq);
      const choices = chunk.choices as { delta?: unknown }[] | undefined;
      if (choices?.[0]) reply = appendRecoveredDelta(reply, choices[0].delta);
    },
    content: () =>
      restoreCarriedPartsFromRaw(reply.reasoningOpen ? `${reply.raw}</think>` : reply.raw, carried, {
        parseThink: reply.parseThink,
      }),
    toolNames: () =>
      carried.flatMap(({ part }) => {
        const { type, toolName } = part as { type?: string; toolName?: string };
        return type === "tool-call" && toolName ? [toolName] : [];
      }),
  };
}

export type ReplyRecorder = ReturnType<typeof createReplyRecorder>;

export interface ChatTurnSnapshot {
  fields: Record<string, unknown>;
  system: unknown;
  features: ChatFeatures;
}

/** Freeze the prompt and settings for comparable rows. Recheck permissions on each turn. */
export async function snapshotChatTurn(): Promise<ChatTurnSnapshot> {
  const chat = await import("@/features/chat/api/chat-adapter");
  const first = SESSION_THREADS[0][0];
  const replay = await chat.buildLocalTokenCountHistory(
    [userMessage("snapshot", first)] as unknown as Parameters<typeof chat.buildLocalTokenCountHistory>[0],
    undefined,
  );
  // Full access can implicitly enable code tools. Build the list without that grant.
  const current = useChatRuntimeStore.getState();
  const extras = await chat.buildLocalTokenCountExtras(
    undefined,
    [{ role: "user", content: first }],
    replay.rolling,
    current.permissionMode === "full"
      ? { ...current, permissionMode: "ask", bypassPermissions: false, confirmToolCalls: true }
      : current,
  );
  const state = useChatRuntimeStore.getState();
  const activeModel = state.models.find((m) => m.id === state.params.checkpoint);
  const seed = modelReadsSamplingSeed(activeModel, state.loadedEngine) ? state.params.seed : null;
  const fields = sessionRequestBody({
    replay,
    extras,
    reasoning: chat.buildLocalTokenCountReasoning(state),
    policy: state,
    seed,
  });
  const system = replay.messages[0]?.role === "system" ? replay.messages[0] : null;
  return { fields, system, features: chatFeatures(fields, system !== null) };
}

/** One turn: the snapshot plus this conversation. `sandboxId` keeps its tools' files apart from other
 *  conversations and out of the open project's folder. */
export async function sessionTurnFields(
  snapshot: ChatTurnSnapshot,
  history: readonly ThreadMessage[],
  sandboxId: string,
): Promise<Record<string, unknown>> {
  const chat = await import("@/features/chat/api/chat-adapter");
  const { messages, rolling: _rolling, ...replay } = await chat.buildLocalTokenCountHistory(
    history as unknown as Parameters<typeof chat.buildLocalTokenCountHistory>[0],
    undefined,
  );
  const turns = messages.filter((m) => m.role !== "system");
  return withSessionPermissions({
    ...snapshot.fields,
    ...replay,
    ...(snapshot.fields.enable_tools === true ? { session_id: sandboxId } : {}),
    messages: snapshot.system ? [snapshot.system, ...turns] : turns,
  }, useChatRuntimeStore.getState());
}

export function chatFeatures(fields: Record<string, unknown>, systemPrompt: boolean): ChatFeatures {
  const enabled = fields.enable_tools === true && Array.isArray(fields.enabled_tools)
    ? (fields.enabled_tools as unknown[]).filter((x): x is string => typeof x === "string")
    : [];
  const effort = typeof fields.reasoning_effort === "string" ? fields.reasoning_effort : null;
  const thinking =
    fields.enable_thinking === false
      ? "off"
      : fields.enable_thinking === true || effort
        ? effort ?? "on"
        : null;
  return {
    tools: enabled,
    mcp: fields.mcp_enabled === true,
    rag: fields.rag_scope !== undefined,
    reasoning: thinking,
    systemPrompt,
    permissionMode: typeof fields.permission_mode === "string" ? fields.permission_mode : null,
    seed: typeof fields.seed === "number" ? fields.seed : null,
  };
}
