// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AUDIO_CPP_MODELS,
  AUDIO_CPP_REPO,
  audioCppModelFor,
  audioCppWorkflowsFor,
  isAudioCppFolderId,
} from "../../audio/audio-cpp-catalog.ts";

export const VOICE_DEFAULT_TTS_MODEL = `${AUDIO_CPP_REPO}/Kokoro-82M-GGUF`;
export const VOICE_DEFAULT_STT_MODEL = "audiocpp-parakeet-tdt-0.6b-v3";

// Voices needing an input voice mode never sends (Maya1: model_specs/maya1.json `instruct` required).
const VOICE_NEEDS_INPUT = new Set([`${AUDIO_CPP_REPO}/Maya1-GGUF`.toLowerCase()]);

export const VOICE_TTS_MODELS: readonly string[] = [
  VOICE_DEFAULT_TTS_MODEL,
  ...AUDIO_CPP_MODELS.filter(
    (model) =>
      model.task === "tts" &&
      model.id !== VOICE_DEFAULT_TTS_MODEL &&
      audioCppWorkflowsFor(model).includes("speak") &&
      !VOICE_NEEDS_INPUT.has(model.id.toLowerCase()),
  ).map((model) => model.id),
];

export function voiceTtsCanClone(id: string | null | undefined): boolean {
  const model = audioCppModelFor(id);
  return model !== null && audioCppWorkflowsFor(model).includes("clone");
}

export function migrateVoiceTtsModel(saved: string | null | undefined): string {
  const id = saved?.trim() ?? "";
  if (!isAudioCppFolderId(id)) return VOICE_DEFAULT_TTS_MODEL;
  return VOICE_TTS_MODELS.some((m) => m.toLowerCase() === id.toLowerCase())
    ? id
    : VOICE_DEFAULT_TTS_MODEL;
}

/** "id" or "id:variant": one voice can ship several files, some of them different models. */
export function voiceRef(id: string, variant: string): string {
  return variant ? `${id}:${variant}` : id;
}

export function splitVoiceRef(ref: string): { id: string; variant: string } {
  const at = ref.indexOf(":");
  return at < 0 ? { id: ref, variant: "" } : { id: ref.slice(0, at), variant: ref.slice(at + 1) };
}

// The whole id: speech is requested by it, so another repo's folder of the same name cannot answer.
export function voiceIdServes(serving: string, id: string): boolean {
  const a = serving.trim().replace(/[\\/]+$/, "").toLowerCase();
  const b = id.trim().replace(/[\\/]+$/, "").toLowerCase();
  return a !== "" && a === b;
}

export function servedVoiceTtsModel(serving: readonly string[]): string | null {
  return VOICE_TTS_MODELS.find((id) => serving.some((s) => voiceIdServes(s, id))) ?? null;
}

// The GPU fit estimate counts the loaded chat model, so a small card refuses the voice; audio.cpp TTS runs on CPU.
export function voiceLoadNeedsCpu(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? "");
  return /enough (free )?memory|out of memory/i.test(message);
}

const builtinSpeakers = new Map<string, readonly string[]>();

export function rememberVoiceSpeakers(modelId: string, values: readonly string[]): void {
  builtinSpeakers.set(modelId.toLowerCase(), values);
}

// A speaker from another model's list must not reach the synthesizer; an unfetched list keeps the saved pick.
export function voiceSpeakerFor(modelId: string, speaker: string): string {
  const values = builtinSpeakers.get(modelId.toLowerCase());
  return speaker && (!values || values.includes(speaker)) ? speaker : "";
}
