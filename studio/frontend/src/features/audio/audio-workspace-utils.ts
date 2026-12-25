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

export function audioModelLabel(id: string): string {
  if (isAudioCppFolderId(id)) return audioCppDisplayName(id);
  if (!/^(?:[a-zA-Z]:[\\/]|[\\/]|~)/.test(id)) {
    // A Hub repo id reads as its name, like the catalog folders: "audio-cpp/Yue2-3B-GGUF" -> "Yue2-3B-GGUF".
    return audioCppNameForFileStem(id) ?? (id.split("/").pop() || id);
  }
  const leaf = id.split(/[\\/]/).filter(Boolean).pop() ?? id;
  return leaf.replace(/_\d{10,}$/, "");
}

export function loadedAudioKind(audioType: string | null | undefined): string {
  if (audioType === AUDIO_CPP_TTS_AUDIO_TYPE || audioType === "audio_vlm") return "speech";
  if (audioType === AUDIO_CPP_MUSIC_AUDIO_TYPE) return "music";
  if (audioType === AUDIO_CPP_SEP_AUDIO_TYPE) return "separation";
  return audioType ?? "audio";
}

export type CreateMode = "speak" | "transcribe";
export type RemoteCodeApproval = {
  trustRemoteCode: true;
  approvedRemoteCodeFingerprint: string | null;
};

export function formatClipDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "0:00";
  const whole = Math.round(seconds);
  const minutes = Math.floor(whole / 60);
  const rest = whole % 60;
  return `${minutes}:${String(rest).padStart(2, "0")}`;
}

// About 150 words a minute, the pace of a calm reader.
const SPOKEN_CHARS_PER_SECOND = 15;

export function spokenLength(text: string): string {
  const chars = text.trim().length;
  const seconds = Math.max(1, Math.round(chars / SPOKEN_CHARS_PER_SECOND));
  return `${chars.toLocaleString()} characters, about ${
    seconds < 60 ? `${seconds} s` : `${Math.round(seconds / 60)} min`
  }`;
}
