// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- Avoid the hub barrel's React and download-manager exports.
import {
  isHfCacheSnapshotPath,
  isOllamaModelId,
  modelIdsMatch,
  publicModelId,
  withoutNamedQuant,
} from "@/features/hub/lib/model-identity";
import type {
  LoraModelOption,
  ModelSelectorChangeMeta,
} from "@/features/model-picker/components/model-selector/types";
import {
  ggufQuantLabel,
  ggufVariantsMatch,
  normalizeGgufVariantIdentity,
  residentModelIdMatches,
} from "../../model-picker/model-config/model-identity";
import { resolveOnlyRememberedGgufVariant } from "../../model-picker/model-config/per-model-config";
import { isExternalModelId } from "../external-providers";

export type ChatModelSwitchTarget = {
  modelId: string;
  ggufVariant?: string | null;
};

// External and Ollama ids are case-sensitive; folding would merge models.
function isExactOnlyIdentity(id: string): boolean {
  return isExternalModelId(id) || isOllamaModelId(id);
}

function sameHfCacheIdentity(left: string, right: string): boolean {
  if (left === right) {
    return true;
  }
  if (isExactOnlyIdentity(left) || isExactOnlyIdentity(right)) {
    return false;
  }
  if (
    residentModelIdMatches(left, right) ||
    residentModelIdMatches(right, left)
  ) {
    return true;
  }
  if (!(isHfCacheSnapshotPath(left) && isHfCacheSnapshotPath(right))) {
    return false;
  }
  const leftRepo = publicModelId(left);
  return (
    leftRepo.includes("/") && modelIdsMatch(leftRepo, publicModelId(right))
  );
}

export function chatModelIsResident(
  createdModel: ChatModelSwitchTarget,
  checkpoint: string,
  activeGgufVariant: string | null,
): boolean {
  if (!sameHfCacheIdentity(checkpoint, createdModel.modelId)) {
    return false;
  }
  return (
    createdModel.ggufVariant == null ||
    ggufVariantsMatch(createdModel.ggufVariant, activeGgufVariant)
  );
}

export type LoadedChatModelSlot = {
  id: string;
  quant?: string | null;
  checkpoint?: string;
};

export function chatModelLoadedTarget(
  createdModel: ChatModelSwitchTarget,
  loadedModels: readonly LoadedChatModelSlot[],
): ChatModelSwitchTarget | null {
  for (const slot of loadedModels) {
    const checkpoint = withoutNamedQuant(slot.checkpoint ?? slot.id, slot.quant);
    // undefined means the quant lookup is pending, so wait.
    if (
      slot.quant === undefined ||
      !sameHfCacheIdentity(checkpoint, createdModel.modelId)
    ) {
      continue;
    }
    if (createdModel.ggufVariant != null) {
      if (
        !slot.quant ||
        !ggufVariantsMatch(createdModel.ggufVariant, slot.quant)
      ) {
        continue;
      }
    }
    return {
      modelId: checkpoint,
      ggufVariant: slot.quant ?? createdModel.ggufVariant ?? null,
    };
  }
  return null;
}

export function chatModelAutoSwitchTarget(
  createdModel: ChatModelSwitchTarget,
  loadedModels: readonly LoadedChatModelSlot[],
  selectableModelIds: ReadonlySet<string>,
): ChatModelSwitchTarget | null {
  if (isExternalModelId(createdModel.modelId)) {
    return selectableModelIds.has(createdModel.modelId)
      ? { modelId: createdModel.modelId, ggufVariant: null }
      : null;
  }
  return chatModelLoadedTarget(createdModel, loadedModels);
}

/** Leaves before the lists are read, or a question sent meanwhile goes out; `left` is taken back if the chat's model is gone. */
export function stepConnectedModelInLocalChat(input: {
  checkpoint: string;
  left: string;
  onDevice: boolean;
  listed: boolean;
}): { checkpoint: string; left: string } {
  const { checkpoint, left, onDevice, listed } = input;
  if (listed && !onDevice) return { checkpoint: isExternalModelId(checkpoint) ? checkpoint : left || checkpoint, left: "" };
  if (!isExternalModelId(checkpoint)) return { checkpoint, left };
  return { checkpoint: "", left: checkpoint };
}

export type ChatModelAutoSwitch = { threadId?: string; settled: boolean; loadsEnded?: number };

export function stepChatModelAutoSwitch(
  previous: ChatModelAutoSwitch,
  input: {
    threadId: string | undefined;
    active: boolean;
    resident: boolean;
    writePending: boolean;
    loadedTarget: ChatModelSwitchTarget | null;
    modelLoading: boolean;
    loadsEnded: number;
  },
): { state: ChatModelAutoSwitch; switchTo: ChatModelSwitchTarget | null } {
  if (!(input.active && input.threadId)) {
    return { state: { threadId: undefined, settled: false }, switchTo: null };
  }
  // A load that ends selects its model, whichever chat is open.
  const state =
    previous.threadId === input.threadId && previous.loadsEnded === input.loadsEnded
      ? previous
      : { threadId: input.threadId, settled: false, loadsEnded: input.loadsEnded };
  if (state.settled) {
    return { state, switchTo: null };
  }
  if (input.resident) {
    return input.writePending
      ? { state, switchTo: null }
      : { state: { ...state, settled: true }, switchTo: null };
  }
  // A connected model can be selected beside a load, a local one would displace it.
  if (!input.loadedTarget || (input.modelLoading && !isExternalModelId(input.loadedTarget.modelId))) {
    return { state, switchTo: null };
  }
  return { state: { ...state, settled: true }, switchTo: input.loadedTarget };
}

export function chatModelSelectableId(
  modelId: string,
  selectableModelIds: ReadonlySet<string>,
): string | null {
  if (selectableModelIds.has(modelId)) {
    return modelId;
  }
  for (const id of selectableModelIds) {
    if (sameHfCacheIdentity(id, modelId)) {
      return id;
    }
  }
  return null;
}

type ChatModelThreadSnapshot = {
  id: string;
  modelId?: string | null;
  modelGgufVariant?: string | null;
};

export function resolveChatModelSwitchTarget(
  target: ChatModelSwitchTarget,
): ChatModelSwitchTarget {
  if (target.ggufVariant) {
    return target;
  }
  const remembered = resolveOnlyRememberedGgufVariant(target.modelId);
  const basename = target.modelId.replace(/\\/g, "/").split("/").pop() ?? "";
  if (
    !remembered ||
    normalizeGgufVariantIdentity(ggufQuantLabel(`${basename}.gguf`)) !==
      normalizeGgufVariantIdentity(remembered.ggufVariant)
  ) {
    return target;
  }
  return { ...target, ggufVariant: remembered.ggufVariant };
}

function chatModelSwitchTargetFromThread(
  thread: ChatModelThreadSnapshot | null | undefined,
): ChatModelSwitchTarget | null {
  return thread?.modelId
    ? resolveChatModelSwitchTarget({
        modelId: thread.modelId,
        ggufVariant: thread.modelGgufVariant ?? null,
      })
    : null;
}

function sameSwitchTarget(
  a: ChatModelSwitchTarget | null,
  b: ChatModelSwitchTarget | null,
): boolean {
  return (
    (a?.modelId ?? null) === (b?.modelId ?? null) &&
    (a?.ggufVariant ?? null) === (b?.ggufVariant ?? null)
  );
}

export function createChatModelHistoryReader(
  threadId: string,
  onModel: (model: ChatModelSwitchTarget | null) => void,
) {
  let disposed = false;
  let updateSeen = false;
  // undefined until first emit, so an initial null reaches the caller.
  let emitted: ChatModelSwitchTarget | null | undefined;
  const emit = (model: ChatModelSwitchTarget | null): void => {
    if (emitted !== undefined && sameSwitchTarget(emitted, model)) {
      return;
    }
    emitted = model;
    onModel(model);
  };
  return {
    applyInitial(thread: ChatModelThreadSnapshot | null | undefined): void {
      if (disposed || updateSeen) {
        return;
      }
      emit(chatModelSwitchTargetFromThread(thread));
    },
    applyUpdate(thread: ChatModelThreadSnapshot): void {
      if (disposed || thread.id !== threadId) {
        return;
      }
      updateSeen = true;
      emit(chatModelSwitchTargetFromThread(thread));
    },
    invalidate(): void {
      if (disposed) {
        return;
      }
      updateSeen = true;
      emitted = undefined;
      onModel(null);
    },
    dispose(): void {
      disposed = true;
    },
  };
}

/** Without this, local rows resolve isGguf false and /load drops llama.cpp flags. */
export function chatModelSwitchMeta(
  target: ChatModelSwitchTarget,
  loraModels: readonly LoraModelOption[],
): Partial<ModelSelectorChangeMeta> | undefined {
  const resolvedTarget = resolveChatModelSwitchTarget(target);
  const row = loraModels.find((model) => model.id === resolvedTarget.modelId);
  const ggufVariant = resolvedTarget.ggufVariant || undefined;
  if (!row) {
    return ggufVariant ? { ggufVariant } : undefined;
  }
  const isLocal = row.source === "local";
  return {
    source: isLocal ? "local" : row.source === "exported" ? "exported" : "lora",
    isLora:
      !isLocal &&
      !row.ggufBase &&
      row.exportType !== "merged" &&
      row.exportType !== "gguf",
    isDownloaded: true,
    isGguf:
      row.isDirectGguf === true || Boolean(row.ggufBase) || Boolean(ggufVariant),
    ...(ggufVariant ? { ggufVariant } : {}),
  };
}
