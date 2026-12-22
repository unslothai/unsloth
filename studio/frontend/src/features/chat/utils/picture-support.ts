// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  loadConnectionsEnabled,
  loadExternalProviders,
  parseExternalModelId,
  providerModelSupportsVision,
  providerModelTakesMcpImages,
} from "../external-providers";
import { chatModelLoaded } from "../lib/chat-model-loaded";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { getImageInputUnavailableReason } from "./image-input-support";

/** Whether the picked model reads pictures, for ones Unsloth adds by itself: no is silent, and so is not knowing yet. */
export function pickedModelTakesPictures(): boolean {
  const state = useChatRuntimeStore.getState();
  const { checkpoint } = state.params;
  const activeModel = state.models.find((model) => model.id === checkpoint);
  const external = parseExternalModelId(checkpoint);
  const provider =
    external && loadConnectionsEnabled()
      ? loadExternalProviders().find((candidate) => candidate.id === external.providerId)
      : undefined;
  if (external && !providerModelTakesMcpImages(provider?.providerType, external.modelId, provider)) return false;
  const modelLoaded = chatModelLoaded({
    checkpoint,
    modelLoading: state.modelLoading,
    isExternalModel: external !== null,
    residentCheckpoint: state.residentCheckpoint,
  });
  // Sending loads it, and a text-only one would then refuse the whole message.
  if (!modelLoaded) return activeModel?.isVision === true;
  return (
    getImageInputUnavailableReason({
      activeModel,
      isExternalModel: external !== null,
      externalSupportsVision: providerModelSupportsVision(provider?.providerType, external?.modelId),
      loadedIsMultimodal: state.loadedIsMultimodal,
      modelLoaded,
      visionDisabledByUser: state.loadedVisionDisabledByUser,
      mmprojFallbackReason: state.mmprojFallbackReason,
    }) === null
  );
}
