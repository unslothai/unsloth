// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { resolveExternalRouting } from "@/features/chat/utils/chat-title";
import type { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { castOf } from "./prompt/round";
import { routeSpeakerModel, speakerModelOf, speakerModelValue } from "./speaker-model";
import { useCharactersStore } from "./store";
import type { Character, CharacterModel } from "./types";

type ChatRuntime = Pick<
  ReturnType<typeof useChatRuntimeStore.getState>,
  "activeThreadId" | "activeGgufVariant" | "loadedModels" | "params"
>;

/** The character's own model when its next turn runs on it, null when the chat's model answers. */
export function ownAnsweringModel(
  character: Pick<Character, "model" | "assistant"> | undefined,
  runtime: Pick<ChatRuntime, "activeGgufVariant" | "loadedModels"> & { params: { checkpoint: string } },
  failed?: ReadonlySet<string>,
): CharacterModel | null {
  const own = speakerModelOf(character);
  if (!own) return null;
  const { kind } = routeSpeakerModel(own.model, {
    chatCheckpoint: runtime.params.checkpoint,
    chatVariant: runtime.activeGgufVariant ?? null,
    loadedModels: runtime.loadedModels,
    externalAvailable: (id) => resolveExternalRouting(id).kind === "external",
  });
  if (kind === "load" && (own.preferred || failed?.has(speakerModelValue(own.model) ?? ""))) return null;
  return kind === "local" || kind === "external" || kind === "load" ? own.model : null;
}

export function characterModelAnswers(runtime: ChatRuntime): boolean {
  const { scenes, characters } = useCharactersStore.getState();
  const scene = runtime.activeThreadId ? scenes[runtime.activeThreadId] : null;
  if (!scene) return false;
  return castOf(scene, characters).some((character) => ownAnsweringModel(character, runtime) !== null);
}
