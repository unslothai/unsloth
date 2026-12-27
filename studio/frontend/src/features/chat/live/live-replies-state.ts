// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// What the live replies guide needs from a model. Only the server can read a model's own prompt.

import { authFetch } from "@/features/auth";
import { useEffect, useState } from "react";
import { parseExternalModelId } from "../external-providers";
import { codeToolsOn, useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useGlobalSystemPromptStore } from "../stores/global-system-prompt-store";
import type { LiveRepliesState } from "./live-replies";

const answers = new Map<string, LiveRepliesState>();

async function askServer(model: string, toolText: boolean): Promise<LiveRepliesState | null> {
  const external = parseExternalModelId(model);
  const query = new URLSearchParams({ model: external?.modelId ?? model });
  if (external) query.set("provider_id", external.providerId);
  if (toolText) query.set("tools", "true");
  const response = await authFetch(`/api/inference/live-replies-state?${query}`);
  if (!response.ok) return null;
  const { state } = (await response.json()) as { state?: unknown };
  return state === "ready" || state === "needs_prompt" || state === "unsupported" || state === "needs_context"
    ? state
    : null;
}

export function addsToolText(state: ReturnType<typeof useChatRuntimeStore.getState>): boolean {
  const tools = state.toolsEnabled || codeToolsOn(state) || state.mcpEnabledForChat || state.ragEnabled;
  return state.supportsTools && tools && state.autoCompactEnabled && !state.incognito;
}

async function sendsInstructions(threadId: string | null): Promise<boolean> {
  const { projectInstructionsFor } = await import("../api/chat-adapter");
  return (await projectInstructionsFor(threadId ?? undefined)) !== "";
}

export async function readLiveRepliesState(
  model: string,
  version: string | number | null,
  threadId: string | null,
  toolText: boolean,
): Promise<LiveRepliesState | null> {
  const key = JSON.stringify([model, version, toolText]);
  const state = answers.get(key) ?? (await askServer(model, toolText));
  // Nothing here notices when a connection's window changes: Ollama tells it only once the model is loaded.
  if (state === "needs_context" || (state === "ready" && parseExternalModelId(model))) return state;
  if (state === "needs_prompt") return (await sendsInstructions(threadId)) ? "ready" : state;
  if (state) answers.set(key, state);
  return state;
}

export function useLiveRepliesState(
  model: string,
  version: string | number | null,
  threadId: string | null,
  ask: boolean,
): LiveRepliesState | null {
  const toolText = useChatRuntimeStore(addsToolText);
  const key = JSON.stringify([model, version, toolText]);
  const [answer, setAnswer] = useState<{ key: string; state: LiveRepliesState | null } | null>(null);
  const projectId = useChatRuntimeStore((s) => s.activeProjectId);
  const globalPrompt = useGlobalSystemPromptStore((s) => s.systemPrompt);
  useEffect(() => {
    if (!ask) return;
    let gone = false;
    readLiveRepliesState(model, version, threadId, toolText).then(
      (state) => {
        if (!gone) setAnswer({ key, state });
      },
      () => undefined,
    );
    return () => {
      gone = true;
    };
  }, [ask, key, model, version, threadId, toolText, projectId, globalPrompt]);
  return answer?.key === key ? answer.state : null;
}
