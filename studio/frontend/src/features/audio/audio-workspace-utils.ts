// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AUDIO_CPP_MUSIC_AUDIO_TYPE,
  AUDIO_CPP_SEP_AUDIO_TYPE,
  AUDIO_CPP_TTS_AUDIO_TYPE,
  audioCppDisplayName,
  audioCppNameForFileStem,
  isAudioCppFolderId,
} from "./audio-cpp-catalog";
import {
  isNpuSttModel,
  NPU_STT_MODEL_NAME,
  NPU_TTS_AUDIO_TYPE,
  npuTtsModelFor,
} from "./npu-speech";
import { lettersToSay } from "./text-language";

export function audioModelLabel(id: string): string {
  if (isAudioCppFolderId(id)) return audioCppDisplayName(id);
  if (isNpuSttModel(id)) return NPU_STT_MODEL_NAME;
  const npu = npuTtsModelFor(id);
  if (npu) return npu.name;
  if (!/^(?:[a-zA-Z]:[\\/]|[\\/]|~)/.test(id)) {
    return audioCppNameForFileStem(id) ?? (id.split("/").pop() || id);
  }
  const leaf = id.split(/[\\/]/).filter(Boolean).pop() ?? id;
  return leaf.replace(/_\d{10,}$/, "");
}

export function loadedAudioKind(audioType: string | null | undefined): string {
  if (
    audioType === AUDIO_CPP_TTS_AUDIO_TYPE ||
    audioType === NPU_TTS_AUDIO_TYPE ||
    audioType === "audio_vlm"
  )
    return "speech";
  if (audioType === AUDIO_CPP_MUSIC_AUDIO_TYPE) return "music";
  if (audioType === AUDIO_CPP_SEP_AUDIO_TYPE) return "separation";
  return audioType ?? "audio";
}

export type CreateMode = "speak" | "transcribe";
export type RemoteCodeApproval = {
  trustRemoteCode: true;
  approvedRemoteCodeFingerprint: string | null;
};

const SPOKEN_CHARS_PER_SECOND = 15;

export function spokenTime(text: string): string {
  const seconds = Math.max(1, Math.round(lettersToSay(text.trim()) / SPOKEN_CHARS_PER_SECOND));
  return `about ${seconds < 60 ? `${seconds} s` : `${Math.round(seconds / 60)} min`}`;
}
