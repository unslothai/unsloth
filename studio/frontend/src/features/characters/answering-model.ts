// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { resolveExternalRouting } from "@/features/chat/utils/chat-title";
import type { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { castOf } from "./prompt/round";
import { routeSpeakerModel, speakerModelOf } from "./speaker-model";
import { useCharactersStore } from "./store";
import type { Character } from "./types";

type ChatRuntime = Pick<
  ReturnType<typeof useChatRuntimeStore.getState>,
  "activeThreadId" | "activeGgufVariant" | "loadedModels" | "params"
>;

/** Null when the chat's model answers for the character. */
export function ownAnsweringModel(character: Character | undefined, runtime: ChatRuntime): string | null {
  const own = speakerModelOf(character);
  if (!own) return null;
  const { kind } = routeSpeakerModel(own.model, {
    chatCheckpoint: runtime.params.checkpoint,
    chatVariant: runtime.activeGgufVariant ?? null,
    loadedModels: runtime.loadedModels,
    externalAvailable: (id) => resolveExternalRouting(id).kind === "external",
  });
  return kind === "local" || kind === "external" || (kind === "load" && !own.preferred) ? own.model.id : null;
}

export function characterModelAnswers(runtime: ChatRuntime): boolean {
  const { scenes, characters } = useCharactersStore.getState();
  const scene = runtime.activeThreadId ? scenes[runtime.activeThreadId] : null;
  if (!scene) return false;
  return castOf(scene, characters).some((character) => ownAnsweringModel(character, runtime) !== null);
}
