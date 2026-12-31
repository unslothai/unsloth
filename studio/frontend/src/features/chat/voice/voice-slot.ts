// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { npuTtsModelFor } from "@/features/audio/npu-speech";
import { downloadNpuTts } from "@/features/audio/npu-tts-download";
import {
  getInferenceStatus,
  loadModel,
  unloadModel,
} from "@/features/chat/api/chat-api";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { splitVoiceRef, voiceIdServes, voiceLoadNeedsCpu } from "./voice-models";

export async function voiceServing(ref: string): Promise<boolean> {
  const { id } = splitVoiceRef(ref);
  const status = await getInferenceStatus();
  return (status.serving ?? status.loaded ?? []).some((s) => voiceIdServes(s, id));
}

export async function loadVoice(ref: string): Promise<void> {
  const { id, variant } = splitVoiceRef(ref);
  const npu = npuTtsModelFor(id);
  if (npu && !(await downloadNpuTts(npu))) throw new Error(`${npu.name} is not downloaded.`);
  // Two files of one voice load side by side under one id, and speech would reach either.
  if (!npu && (await voiceServing(id))) await unloadModel({ model_path: id });
  const load = (audio_device: "auto" | "cpu") =>
    loadModel(
      {
        model_path: id,
        gguf_variant: variant || null,
        hf_token: hfApiToken(getHfToken()) ?? null,
        max_seq_length: 0,
        load_in_4bit: false,
        is_lora: false,
        voice: true,
        audio_device,
      },
      // Not "tts": chat treats a tts load as the Audio page taking its slot and drops its model.
      { runtime: "chat" },
    );
  try {
    await load("auto");
  } catch (error) {
    if (npu || !voiceLoadNeedsCpu(error)) throw error;
    await load("cpu");
  }
}

export async function unloadVoice(ref: string): Promise<void> {
  const { id } = splitVoiceRef(ref);
  // Only voice mode speaks with it, so an in-flight sentence is cancelled rather than a 409.
  if (await voiceServing(id)) await unloadModel({ model_path: id, force_cancel_active: true });
}
