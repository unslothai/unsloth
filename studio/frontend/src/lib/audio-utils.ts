// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const AUDIO_ACCEPT =
  "audio/wav,audio/mpeg,audio/webm,audio/ogg,audio/opus,audio/flac,audio/mp4,audio/aac,audio/aiff,audio/x-aiff,audio/x-caf,audio/x-ms-wma,audio/amr,audio/3gpp,audio/x-matroska";
export const AUDIO_ACCEPT_EXTENSIONS =
  ".wav,.mp3,.m4a,.m4b,.ogg,.oga,.opus,.flac,.aac,.aiff,.aif,.aifc,.caf,.wma,.amr,.mp2,.weba,.mka";
/** No .3gp: it claims 3GP video. */
export const AUDIO_ATTACHMENT_ACCEPT = `${AUDIO_ACCEPT},audio/x-m4a,${AUDIO_ACCEPT_EXTENSIONS}`;
export const AUDIO_PICKER_ACCEPT = `${AUDIO_ATTACHMENT_ACCEPT},.3gp`;

export function isAudioAttachmentFile(file: {
  name: string;
  type: string;
}): boolean {
  if (/^audio\//i.test(file.type)) {
    return true;
  }
  const name = file.name.toLowerCase();
  return AUDIO_ACCEPT_EXTENSIONS.split(",").some((ext) => name.endsWith(ext));
}

// Matches STT_AUDIO_RAW_MAX_BYTES.
const MAX_AUDIO_SIZE_MB = 25;
export const MAX_AUDIO_SIZE = MAX_AUDIO_SIZE_MB * 1024 * 1024;
export const MAX_AUDIO_SIZE_LABEL = `${MAX_AUDIO_SIZE_MB}MB`;

export function getAudioSizeError(size: number): string | null {
  return size > MAX_AUDIO_SIZE
    ? `Audio size exceeds ${MAX_AUDIO_SIZE_LABEL} limit`
    : null;
}

// Keep in sync with _MAX_AUDIO_SECONDS in studio/backend/routes/inference.py.
const MAX_AUDIO_MINUTES = 30;
const MIN_LONG_AUDIO_BYTES = MAX_AUDIO_MINUTES * 60 * 512;
const AUDIO_PROBE_TIMEOUT_MS = 2000;

export async function getAudioLengthError(file: File): Promise<string | null> {
  if (file.size < MIN_LONG_AUDIO_BYTES || typeof Audio === "undefined") {
    return null;
  }
  const url = URL.createObjectURL(file);
  const audio = new Audio();
  try {
    const seconds = await new Promise<number>((resolve) => {
      setTimeout(() => resolve(0), AUDIO_PROBE_TIMEOUT_MS);
      audio.onloadedmetadata = () => resolve(audio.duration);
      audio.onerror = () => resolve(0);
      audio.preload = "metadata";
      audio.src = url;
    });
    return Number.isFinite(seconds) && seconds > MAX_AUDIO_MINUTES * 60
      ? `Audio is longer than ${MAX_AUDIO_MINUTES} minutes`
      : null;
  } finally {
    audio.removeAttribute("src");
    URL.revokeObjectURL(url);
  }
}

// Mirrors _MAX_AUDIO_CLIPS_PER_REQUEST; size cap is shared.
export const MAX_AUDIO_FILES = 8;

export function maxAudioFilesFor(
  model: { isMlx?: boolean; chatAudio?: boolean; speaks?: boolean } | undefined,
): number {
  return model?.isMlx && (!model.chatAudio || model.speaks) ? 1 : MAX_AUDIO_FILES;
}

export function getAudioAddError(
  count: number,
  totalSize: number,
  size: number,
  maxFiles: number = MAX_AUDIO_FILES,
): string | null {
  if (count >= maxFiles) {
    return maxFiles === 1
      ? "This model takes one audio file per message. Load a GGUF model to send several."
      : `Up to ${maxFiles} audio files can be attached per message.`;
  }
  if (count > 0 && totalSize + size > MAX_AUDIO_SIZE) {
    return `Audio files together exceed the ${MAX_AUDIO_SIZE_LABEL} per-message limit`;
  }
  return getAudioSizeError(size);
}

export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = reader.result as string;
      const commaIndex = result.indexOf(",");
      resolve(commaIndex >= 0 ? result.slice(commaIndex + 1) : result);
    };
    reader.onerror = () => reject(new Error("Failed to read file"));
    reader.readAsDataURL(file);
  });
}
