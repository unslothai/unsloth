// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ThreadMessage } from "@assistant-ui/react";
import { completeChat } from "@/features/chat/api/chat-api";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
// eslint-disable-next-line no-restricted-imports -- Avoid the hub barrel's React and download-manager exports.
import { servedCheckpoint } from "@/features/hub/lib/model-identity";
import { localCompactionFields, localSamplingFields } from "@/features/chat/utils/local-request-fields";
import { getLocale, translate } from "@/i18n";
import { loadParticipants, promptHistoryOf, toPromptCharacter } from "../chat-runtime";
import { buildImpersonationMessages, stripSpeakerPrefix } from "../prompt/build";
import { characterPromptOptions } from "../preferences-store";
import { useCharactersStore } from "../store";

export async function writeMyReply(threadId: string, messages: readonly ThreadMessage[], signal?: AbortSignal): Promise<string> {
  const scene = useCharactersStore.getState().scenes[threadId];
  if (!scene) throw new Error(translate("characters.chat.noCast", undefined, getLocale()));
  const { cast, persona } = await loadParticipants(scene);
  const { input } = promptHistoryOf(threadId, messages);
  const prompt = buildImpersonationMessages({
    cast: cast.map(toPromptCharacter),
    persona: { name: persona.name, description: persona.description },
    scene: scene.settings,
    ...input,
    options: characterPromptOptions(),
  });
  const { projectInstructionsFor } = await import("@/features/chat/api/chat-adapter");
  const system = await projectInstructionsFor(threadId, prompt.system);
  const state = useChatRuntimeStore.getState();
  const { params } = state;
  const text = await completeChat(
    {
      model: servedCheckpoint(state.loadedModels, params.checkpoint, state.activeGgufVariant),
      messages: [{ role: "system", content: system }, ...prompt.messages],
      max_tokens: 320,
      ...localSamplingFields(params),
      stop: prompt.stop,
      enable_thinking: false,
      enable_tools: false,
      tool_choice: "none",
      enabled_tools: [],
      ...localCompactionFields(state, true),
    },
    { signal, failure: translate("characters.chat.writeFailed", undefined, getLocale()) },
  );
  return stripSpeakerPrefix(text, prompt.user).trim();
}
