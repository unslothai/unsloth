// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ownAnsweringModel } from "./answering-model";
import { isCharacterChat } from "./chat-gate";
import { loadParticipants } from "./chat-runtime";
import { useFailedSpeakerModels } from "./speaker-model";
import { useCharactersStore } from "./store";

/** Everyone in this chat has a model of their own, so the chat's model is never asked. */
export async function onlyOwnModelsAnswer(
  threadId: string,
  loadedModels: Parameters<typeof ownAnsweringModel>[1]["loadedModels"],
): Promise<boolean> {
  const store = useCharactersStore.getState();
  if (!isCharacterChat(threadId, false)(store)) return false;
  const scene = await store.loadScene(threadId);
  if (!scene) return false;
  const { cast } = await loadParticipants(scene);
  const { failed } = useFailedSpeakerModels.getState();
  const runtime = { activeGgufVariant: null, loadedModels, params: { checkpoint: "" } };
  return cast.length > 0 && cast.every((character) => ownAnsweringModel(character, runtime, failed) !== null);
}
