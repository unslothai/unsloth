// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A Benchmarks chat-session turn is built by chat's own builders: the system prompt and history replay,
// the tool, MCP and RAG flags and the reasoning fields chat would send for a local model. It goes to
// /v1/chat/completions with chat's event channel, so the backend runs its own prompt injection and
// tool loop. No thread id is sent, so nothing lands in chat's history, memory or search.

import type { ThreadMessage } from "@assistant-ui/react";
import { useChatRuntimeStore } from "@/features/chat";
import { modelReadsSamplingSeed } from "@/features/chat/types/runtime";
import type { ChatFeatures } from "../lib/bench-math";

export interface SessionToolCall {
  id: string;
  name: string;
  args: Record<string, unknown>;
  argsText: string;
  result?: string;
  provenance?: unknown;
}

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

/** The reply in the shape chat stores it, so the next turn replays it as chat would. */
export function assistantMessage(
  id: string,
  text: string,
  reasoning: string,
  tools: readonly SessionToolCall[],
): ThreadMessage {
  return {
    id,
    role: "assistant",
    createdAt: new Date(0),
    status: { type: "complete", reason: "stop" },
    metadata: { custom: {} },
    content: [
      ...(reasoning ? [{ type: "reasoning", text: reasoning }] : []),
      ...tools.map((t) => ({
        type: "tool-call",
        toolCallId: t.id,
        toolName: t.name,
        args: t.args,
        argsText: t.argsText,
        ...(t.result !== undefined ? { result: t.result } : {}),
        ...(t.provenance ? { provenance: t.provenance } : {}),
      })),
      ...(text ? [{ type: "text", text }] : []),
    ],
  } as unknown as ThreadMessage;
}

/** Chat's request for this history, minus what would tie it to a chat (thread id) or to chat's own
 *  Max Tokens, which the sweep sets. */
export async function chatSessionFields(
  history: readonly ThreadMessage[],
): Promise<{ fields: Record<string, unknown>; features: ChatFeatures }> {
  const chat = await import("@/features/chat/api/chat-adapter");
  const plain = history.map((m) => {
    const content = (m.content as readonly { type: string; text?: string }[]) ?? [];
    return { role: m.role, content: content.map((p) => p.text ?? "").join("\n") };
  });
  const [replay, extras] = await Promise.all([
    chat.buildLocalTokenCountHistory(
      history as unknown as Parameters<typeof chat.buildLocalTokenCountHistory>[0],
      undefined,
    ),
    chat.buildLocalTokenCountExtras(undefined, plain),
  ]);
  const state = useChatRuntimeStore.getState();
  const reasoning = chat.buildLocalTokenCountReasoning(state);
  const { thread_id: _thread, max_tokens: _max, ...tools } = extras;
  // Chat's own rule: "ask" sends true, "full" false, "auto" and "off" omit it.
  const mode = state.permissionMode;
  // Sent only when the loaded model reads one, as chat's request does.
  const activeModel = state.models.find((m) => m.id === state.params.checkpoint);
  const seed = modelReadsSamplingSeed(activeModel, state.loadedEngine) ? state.params.seed : null;
  const fields: Record<string, unknown> = {
    ...replay,
    ...tools,
    ...reasoning,
    ...(mode === "auto" || mode === "off" ? {} : { confirm_tool_calls: mode === "ask" }),
    ...(typeof seed === "number" ? { seed } : {}),
  };
  const system = replay.messages[0]?.role === "system";
  return { fields, features: chatFeatures(fields, system) };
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
