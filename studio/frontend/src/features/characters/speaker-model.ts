// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  chatModelIsResident,
  chatModelLoadedTarget,
  type LoadedChatModelSlot,
} from "@/features/chat/components/chat-model-notice-switch";
import { isExternalModelId } from "@/features/chat/external-providers";
import { compareModelDisplayName } from "@/features/chat/lib/external-model-label";
import { publicModelId } from "@/features/hub/lib/model-identity";
import { taskModelSelection } from "@/features/scheduled-tasks/task-model-pick";
import { create } from "zustand";
import type { Character, CharacterModel } from "./types";

export type SpeakerModelRoute =
  | { kind: "chat" }
  | { kind: "local"; checkpoint: string; variant: string | null }
  | { kind: "external"; checkpoint: string }
  | { kind: "load" }
  | { kind: "fallback" };

// A repo id with an optional `:QUANT`, never a connection id or path: a card can carry it from any install.
const PORTABLE_MODEL = /^([A-Za-z0-9][\w.-]*\/[\w.-]+)(?::([\w.-]+))?$/;

export function speakerModelOf(
  character: Pick<Character, "model" | "assistant"> | undefined,
): { model: CharacterModel; preferred: boolean } | null {
  if (character?.model?.id) return { model: character.model, preferred: false };
  const portable = PORTABLE_MODEL.exec(character?.assistant?.preferredModel?.trim() ?? "");
  if (!portable) return null;
  return { model: portable[2] ? { id: portable[1], variant: portable[2] } : { id: portable[1] }, preferred: true };
}

export function preferredModelOf(model: CharacterModel | null): string | undefined {
  if (!model?.id || isExternalModelId(model.id)) return undefined;
  const repo = publicModelId(model.id);
  if (!PORTABLE_MODEL.test(repo) || repo.includes(":")) return undefined;
  return model.variant ? `${repo}:${model.variant}` : repo;
}

export function routeSpeakerModel(
  model: CharacterModel | null | undefined,
  context: {
    chatCheckpoint: string;
    chatVariant: string | null;
    loadedModels: readonly LoadedChatModelSlot[];
    externalAvailable: (id: string) => boolean;
  },
): SpeakerModelRoute {
  if (!model?.id) return { kind: "chat" };
  if (isExternalModelId(model.id)) {
    if (model.id === context.chatCheckpoint) return { kind: "chat" };
    return context.externalAvailable(model.id) ? { kind: "external", checkpoint: model.id } : { kind: "fallback" };
  }
  const wanted = { modelId: model.id, ggufVariant: model.variant ?? null };
  if (!isExternalModelId(context.chatCheckpoint) && chatModelIsResident(wanted, context.chatCheckpoint, context.chatVariant)) {
    return { kind: "chat" };
  }
  const loaded = chatModelLoadedTarget(wanted, context.loadedModels);
  return loaded ? { kind: "local", checkpoint: loaded.modelId, variant: loaded.ggufVariant ?? null } : { kind: "load" };
}

export function speakerModelLabel(model: CharacterModel | null | undefined, names?: ReadonlyMap<string, string>): string {
  if (!model?.id) return "";
  const name = names?.get(model.id) ?? compareModelDisplayName(model.id);
  return model.variant ? `${name} (${model.variant})` : name;
}

export function speakerModelValue(model: CharacterModel | null | undefined): string | null {
  if (!model?.id) return null;
  return model.variant ? `${model.id}:${model.variant}` : model.id;
}

/** Own models whose last turn could not load them, so the chat's model answered. */
export const useFailedSpeakerModels = create<{ failed: ReadonlySet<string> }>(() => ({ failed: new Set() }));

export function markSpeakerModelFailed(model: CharacterModel | null, isFailed: boolean): void {
  const value = speakerModelValue(model);
  const { failed } = useFailedSpeakerModels.getState();
  if (!value || failed.has(value) === isFailed) return;
  const next = new Set(failed);
  if (isFailed) next.add(value);
  else next.delete(value);
  useFailedSpeakerModels.setState({ failed: next });
}

export function speakerModelFromValue(value: string | null): CharacterModel | null {
  const { id, ggufVariant } = taskModelSelection(value);
  if (!id) return null;
  return ggufVariant ? { id, variant: ggufVariant } : { id };
}
