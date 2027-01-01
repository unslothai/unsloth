// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getInferenceStatus, loadModel, unloadModel } from "@/features/chat/api/chat-api";
import { chatModelIsResident, chatModelLoadedTarget, type LoadedChatModelSlot } from "@/features/chat/components/chat-model-notice-switch";
import { isExternalModelId } from "@/features/chat/external-providers";
import { reasoningCapsFromLoad, resolveInferenceCheckpointId } from "@/features/chat/lib/apply-inference-status-to-store";
import { isSpeechOnlyStatus } from "@/features/chat/lib/speech-only-status";
import { resolvePreserveThinkingOnLoad, type useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { type InferenceStatusResponse, isMultimodalResponse, type LoadModelRequest } from "@/features/chat/types/api";
import { clearChatModelDisplaced, displacedChatModel, markChatModelDisplaced } from "@/features/chat/lib/displaced-chat-model";
import { resolveExternalRouting } from "@/features/chat/utils/chat-title";
import { mergeQueuedModelCapabilities } from "@/features/chat/utils/queued-model-capabilities";
import { servedCheckpoint } from "@/features/hub/lib/model-identity";
import { useHfTokenStore } from "@/features/hub/stores/hf-token-store";
import { loadedContextFields } from "@/features/model-picker/model-config/per-model-config";
import { getLocale, translate } from "@/i18n";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import { toast } from "@/lib/toast";
import type { CharacterTurn } from "./chat-runtime";
import { markSpeakerModelFailed, routeSpeakerModel, speakerModelLabel, speakerModelOf } from "./speaker-model";
import type { CharacterModel, CharacterReplyMeta } from "./types";

type ChatRuntime = ReturnType<typeof useChatRuntimeStore.getState>;

export type SpeakerModelRun = {
  runtime: ChatRuntime;
  meta?: Pick<CharacterReplyMeta, "model" | "modelFallback">;
  chatModel?: { checkpoint: string; variant: string | null };
  matchedAssignment?: boolean;
  /** Slot name the status check confirmed; the store's may be stale. */
  served?: string;
  status?: InferenceStatusResponse;
};

/** Read fresh: the store's copy only updates while a chat page polls. */
export async function fetchServingModels(signal?: AbortSignal): Promise<LoadedChatModelSlot[]> {
  const status = await getInferenceStatus(signal);
  const ids = status.serving ?? [];
  return ids.map((id, index) => ({
    id,
    checkpoint: status.serving_checkpoints?.[index] || id,
    quant: status.serving_quants?.[index] ?? null,
  }));
}

export function withSpeakerStatus(runtime: ChatRuntime, checkpoint: string, status: InferenceStatusResponse): ChatRuntime {
  const context = loadedContextFields(status);
  return {
    ...runtime,
    params: { ...runtime.params, checkpoint },
    activeGgufVariant: status.gguf_variant ?? null,
    activeNativePathToken: null,
    supportsTools: status.supports_tools ?? false,
    supportsReasoning: status.supports_reasoning ?? false,
    reasoningAlwaysOn: status.reasoning_always_on ?? false,
    ...reasoningCapsFromLoad(status),
    supportsPreserveThinking: status.supports_preserve_thinking ?? false,
    preserveThinking: resolvePreserveThinkingOnLoad(status),
    loadedContextLength: context.loadedContextLength,
    loadedIsGguf: context.loadedIsGguf,
    loadedIsMlx: context.loadedIsMlx,
    loadedIsMultimodal: isMultimodalResponse(status),
    loadedVisionDisabledByUser: status.vision_disabled_by_user ?? false,
    loadedVisionNeedsGpu: status.vision_needs_gpu ?? false,
    mmprojFallbackReason: status.mmproj_fallback_reason ?? null,
    models: mergeQueuedModelCapabilities(runtime.models, checkpoint, {
      isVision: status.is_vision ?? false,
      isGguf: status.is_gguf ?? false,
      isMlx: status.is_mlx ?? false,
      isAudio: status.is_audio ?? false,
      audioType: status.audio_type ?? null,
      hasAudioInput: status.has_audio_input ?? false,
      hasVideoInput: status.has_video_input ?? false,
      speaks: status.speaks ?? false,
      chatAudio: status.chat_audio ?? false,
    }),
  };
}

function servesModel(status: InferenceStatusResponse, checkpoint: string, variant: string | null): boolean {
  const served = resolveInferenceCheckpointId(status);
  return (
    Boolean(served) &&
    !isSpeechOnlyStatus(status) &&
    !status.is_diffusion &&
    chatModelIsResident({ modelId: checkpoint, ggufVariant: variant }, served!, status.gguf_variant ?? null)
  );
}

async function loadSpeakerModel(model: CharacterModel, signal: AbortSignal): Promise<boolean> {
  // Aborting the fetch does not stop the server's load; this cancel id does.
  const loadRequestId = createNavigationNonce();
  let sent = false;
  const cancel = () => {
    if (sent) void unloadModel({ model_path: model.id, cancel_load_request_id: loadRequestId }).catch(() => {});
  };
  signal.addEventListener("abort", cancel, { once: true });
  try {
    // Unsent fields come from the model's saved settings.
    const request = {
      model_path: model.id,
      gguf_variant: model.variant ?? null,
      hf_token: useHfTokenStore.getState().token || null,
      alongside: true,
      use_saved_settings: true,
      load_request_id: loadRequestId,
    } as LoadModelRequest;
    await loadModel(
      request,
      {
        signal,
        runtime: "character",
        onRequestStart: () => {
          sent = true;
        },
      },
    );
    return true;
  } catch {
    signal.throwIfAborted();
    return false;
  } finally {
    signal.removeEventListener("abort", cancel);
  }
}

export async function restoreDisplacedChatModel(checkpoint: string, variant: string | null, signal: AbortSignal): Promise<void> {
  const held = displacedChatModel();
  if (!held) return;
  if (held.checkpoint !== checkpoint || held.variant !== variant) {
    clearChatModelDisplaced(held);
    return;
  }
  const serving = await fetchServingModels(signal).catch(() => null);
  signal.throwIfAborted();
  if (!serving) return;
  if (
    chatModelLoadedTarget({ modelId: checkpoint, ggufVariant: variant }, serving) ||
    (await loadSpeakerModel(variant ? { id: checkpoint, variant } : { id: checkpoint }, signal))
  ) {
    clearChatModelDisplaced(held);
  }
}

const noticed = new Set<string>();

function noticeFallback(turn: CharacterTurn, name: string, model: string): void {
  const key = `${turn.scene.threadId}\u0000${turn.speaker.speakerId}\u0000${model}`;
  if (noticed.has(key)) return;
  noticed.add(key);
  const locale = getLocale();
  toast.info(translate("characters.speakerModel.fallbackTitle", { name }, locale), {
    description: translate("characters.speakerModel.fallbackBody", { model }, locale),
  });
}

// chatThinking: the chat's choice before model limits (Kimi K2 can't search and think).
export async function speakerModelRun(
  turn: CharacterTurn,
  runtime: ChatRuntime,
  signal: AbortSignal,
  chatThinking = runtime.reasoningEnabled,
  announceFallback = true,
): Promise<SpeakerModelRun> {
  const restoreChat = () =>
    restoreDisplacedChatModel(
      runtime.params.checkpoint,
      isExternalModelId(runtime.params.checkpoint) ? null : (runtime.activeGgufVariant ?? null),
      signal,
    );
  if (!turn.cast.some((character) => speakerModelOf(character))) {
    await restoreChat();
    return { runtime };
  }
  const speaker = turn.cast.find((character) => character.id === turn.speaker.speakerId);
  const chosen = speakerModelOf(speaker);
  const own = chosen?.model ?? null;
  // A preferred model is only a composer hint, so a miss stays quiet.
  const quiet = !turn.cast.some((character) => speakerModelOf(character)?.preferred === false);
  const names = new Map(runtime.models.map((model) => [model.id, model.name]));
  const chatCheckpoint = runtime.params.checkpoint;
  const chatVariant = isExternalModelId(chatCheckpoint) ? null : (runtime.activeGgufVariant ?? null);
  const chatLabel = speakerModelLabel({ id: chatCheckpoint, ...(chatVariant ? { variant: chatVariant } : {}) }, names);
  const readServing = async () => {
    const serving = own && !isExternalModelId(own.id) ? await fetchServingModels(signal).catch(() => []) : runtime.loadedModels;
    signal.throwIfAborted();
    return serving;
  };
  const routeOn = (serving: readonly LoadedChatModelSlot[]) =>
    routeSpeakerModel(own, {
      chatCheckpoint,
      chatVariant,
      loadedModels: serving,
      externalAvailable: (id) => resolveExternalRouting(id).kind === "external",
    });
  let loadedModels = await readServing();
  let route = routeOn(loadedModels);
  if (route.kind === "load" && own && !chosen?.preferred) {
    // Marked first: a failed load may still have unloaded the chat's model.
    if (chatCheckpoint && !isExternalModelId(chatCheckpoint)) markChatModelDisplaced({ checkpoint: chatCheckpoint, variant: chatVariant });
    if (await loadSpeakerModel(own, signal)) {
      loadedModels = await readServing();
      route = routeOn(loadedModels);
    }
  }
  const chatModel = { checkpoint: chatCheckpoint, variant: runtime.activeGgufVariant ?? null };
  if (route.kind === "chat") {
    await restoreChat();
    return quiet ? { runtime } : { runtime, meta: { model: chatLabel }, matchedAssignment: chosen?.preferred === false };
  }
  if (route.kind === "external") {
    return {
      runtime: { ...runtime, reasoningEnabled: chatThinking, params: { ...runtime.params, checkpoint: route.checkpoint } },
      meta: { model: speakerModelLabel(own, names) },
      chatModel,
    };
  }
  if (route.kind === "local") {
    const served = servedCheckpoint(loadedModels, route.checkpoint, route.variant);
    const status = await getInferenceStatus(signal, served).catch(() => null);
    signal.throwIfAborted();
    if (status && servesModel(status, route.checkpoint, route.variant)) {
      markSpeakerModelFailed(own, false);
      return {
        runtime: withSpeakerStatus({ ...runtime, reasoningEnabled: chatThinking }, route.checkpoint, status),
        meta: { model: speakerModelLabel(own, names) },
        chatModel,
        served,
        status,
      };
    }
  }
  await restoreChat();
  if (quiet || chosen?.preferred) return quiet ? { runtime } : { runtime, meta: { model: chatLabel } };
  markSpeakerModelFailed(own, true);
  if (announceFallback) noticeFallback(turn, speaker?.name ?? "", speakerModelLabel(own, names));
  return { runtime, meta: { model: chatLabel, modelFallback: true } };
}
