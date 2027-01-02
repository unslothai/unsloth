// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { chatModelReadsAloud } from "@/features/audio/audio-page-policy";
import {
  AUDIO_DEVICE_KEY,
  TTS_MAX_TOKENS,
  TTS_PROMPT_CONTEXT_RESERVE,
} from "@/features/audio/audio-workspace-constants";
import { audioModelLabel } from "@/features/audio/audio-workspace-utils";
import { npuTtsModelFor } from "@/features/audio/npu-speech";
import { authFetch } from "@/features/auth";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { toast } from "@/lib/toast";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { audioModelsFromCatalog } from "../../settings/api/openai-model-catalog";
import { loadModel, unloadModel } from "../api/chat-api";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import type { LoadModelRequest } from "../types/api";

type LoadRecipe = Omit<
  LoadModelRequest,
  "load_request_id" | "force_cancel_active" | "hf_token"
>;

interface SpeechModelLoadsState {
  recipes: Record<string, LoadRecipe>;
  record: (request: LoadModelRequest) => void;
}

export const useSpeechModelLoadsStore = create<SpeechModelLoadsState>()(
  persist(
    (set) => ({
      recipes: {},
      record: ({
        load_request_id: _id,
        force_cancel_active: _force,
        hf_token: _token,
        ...recipe
      }) =>
        set((state) => ({
          recipes: {
            ...state.recipes,
            [recipe.model_path.toLowerCase()]: recipe,
          },
        })),
    }),
    { name: "unsloth_speech_model_loads", version: 1 },
  ),
);

export class SpeechModelNotLoadedError extends Error {
  constructor(label: string) {
    super(`${label} is not loaded. Press play on a message to load it.`);
    this.name = "SpeechModelNotLoadedError";
  }
}

export async function loadedSpeechModels(signal?: AbortSignal): Promise<string[]> {
  const res = await authFetch("/api/inference/loaded-models", { signal });
  if (!res.ok) return [];
  return audioModelsFromCatalog(await res.json())
    .filter((m) => m.loaded && m.task === "text-to-speech")
    .map((m) => m.id);
}

const GGUF_PATH = /(?:^|[-/])gguf(?:$|[-/])|\.gguf$/i;

function recipeFor(modelPath: string, variant: string | undefined): LoadRecipe {
  const saved =
    useSpeechModelLoadsStore.getState().recipes[modelPath.toLowerCase()];
  if (saved && (!variant || saved.gguf_variant === variant)) return saved;
  let cpu = false;
  try {
    cpu = localStorage.getItem(AUDIO_DEVICE_KEY) === "cpu";
  } catch {
  }
  return {
    model_path: modelPath,
    max_seq_length: TTS_MAX_TOKENS + TTS_PROMPT_CONTEXT_RESERVE,
    load_in_4bit: false,
    is_lora: false,
    gguf_variant: variant ?? null,
    trust_remote_code: false,
    alongside: true,
    audio_device: cpu ? "cpu" : "auto",
    // GGUF ignores audio_device: CPU placement is zero GPU layers.
    ...(cpu && (variant || GGUF_PATH.test(modelPath))
      ? { gpu_memory_mode: "manual" as const, gpu_layers: 0, speculative_type: "off" as const }
      : {}),
  };
}

const inFlight = new Map<string, Promise<string>>();

async function loadSpeechModel(
  modelPath: string,
  variant: string | undefined,
  label: string,
): Promise<string> {
  const onNpu = npuTtsModelFor(modelPath) !== null;
  const replacesChat = !onNpu && !useChatRuntimeStore.getState().keepModelsLoaded;
  const toastId = toast.loading(`Loading voice model ${label}…`, {
    description: onNpu
      ? "Read aloud starts once it is ready. The chat model stays loaded."
      : replacesChat
      ? "Read aloud starts once it is ready; a model not on this device downloads first. Keep multiple models loaded is Off, so this unloads the chat model."
      : "Read aloud starts once it is ready; a model not on this device downloads first. It then stays loaded.",
  });
  try {
    const res = await loadModel(
      {
        ...recipeFor(modelPath, variant),
        load_request_id: crypto.randomUUID(),
        hf_token: hfApiToken(getHfToken()) ?? null,
      },
      { runtime: "tts" },
    );
    if (!res.is_audio && !chatModelReadsAloud(res))
      throw new Error(`${label} is not a text-to-speech model.`);
    toast.success(`${label} is ready`, { id: toastId, description: undefined });
    return res.model || modelPath;
  } catch (error) {
    toast.dismiss(toastId);
    throw error;
  }
}

/** Loads on a play click, never on auto read. */
export async function ensureSpeechModel(
  modelPath: string,
  variant: string | undefined,
  options: { automatic: boolean; signal?: AbortSignal },
): Promise<string> {
  const key = modelPath.toLowerCase();
  const pending = inFlight.get(key);
  if (pending) return pending;
  const findLoaded = async (signal?: AbortSignal) =>
    (await loadedSpeechModels(signal)).find((id) => id.toLowerCase() === key);
  if (options.automatic) {
    const loaded = await findLoaded(options.signal);
    if (loaded) return loaded;
    throw new SpeechModelNotLoadedError(audioModelLabel(modelPath));
  }
  // Registered before the first await so chunks share one load; ignores the read's signal.
  const load = (async () =>
    (await findLoaded()) ??
    loadSpeechModel(modelPath, variant, audioModelLabel(modelPath)))().finally(
    () => inFlight.delete(key),
  );
  inFlight.set(key, load);
  return load;
}

export async function unloadSpeechModel(modelId: string): Promise<void> {
  await unloadModel({ model_path: modelId });
}
