// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  chatModelIsResident,
  chatModelLoadedTarget,
  type LoadedChatModelSlot,
} from "@/features/chat/components/chat-model-notice-switch";
import { buildExternalModelId, isExternalModelId } from "@/features/chat/external-providers";
import type { ExternalProviderConfig } from "@/features/chat/external-providers";
import { compareModelDisplayName } from "@/features/chat/lib/external-model-label";
import { publicModelId, withoutNamedQuant } from "@/features/hub/lib/model-identity";
import type { Character, CharacterModel } from "./types";

export type SpeakerModelRoute =
  | { kind: "chat" }
  | { kind: "local"; checkpoint: string; variant: string | null }
  | { kind: "external"; checkpoint: string }
  | { kind: "fallback" };

// A Hugging Face repo id with an optional `:QUANT`: never a connection id or a path, which name this install.
const PORTABLE_MODEL = /^([A-Za-z0-9][\w.-]*\/[\w.-]+)(?::([\w.-]+))?$/;

/** The character's own model, else an assistant's preferred one, which a card may carry from anywhere. */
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

/** Never loads anything: a model that is not loaded, or a connection that is off, falls back to the chat's model. */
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
  return loaded ? { kind: "local", checkpoint: loaded.modelId, variant: loaded.ggufVariant ?? null } : { kind: "fallback" };
}

export function speakerModelLabel(model: CharacterModel | null | undefined, names?: ReadonlyMap<string, string>): string {
  if (!model?.id) return "";
  const name = names?.get(model.id) ?? compareModelDisplayName(model.id);
  return model.variant ? `${name} (${model.variant})` : name;
}

export type SpeakerModelOption = { value: CharacterModel; label: string; group: "loaded" | "connection" };

export function speakerModelOptions(
  serving: readonly { checkpoint: string; quant: string | null }[],
  providers: readonly Pick<ExternalProviderConfig, "id" | "name" | "models">[],
  names?: ReadonlyMap<string, string>,
): SpeakerModelOption[] {
  const options: SpeakerModelOption[] = [];
  const seen = new Set<string>();
  for (const { checkpoint, quant } of serving) {
    const value: CharacterModel = quant ? { id: withoutNamedQuant(checkpoint, quant), variant: quant } : { id: checkpoint };
    const key = speakerModelKey(value);
    if (seen.has(key)) continue;
    seen.add(key);
    options.push({ value, label: speakerModelLabel(value, names), group: "loaded" });
  }
  for (const provider of providers) {
    for (const modelId of provider.models) {
      const value = { id: buildExternalModelId(provider.id, modelId) };
      if (seen.has(value.id)) continue;
      seen.add(value.id);
      options.push({ value, label: `${speakerModelLabel(value, names)} · ${provider.name}`, group: "connection" });
    }
  }
  return options;
}

export function speakerModelKey(model: CharacterModel): string {
  return model.variant ? `${model.id}\u0000${model.variant}` : model.id;
}
