// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// wav and mp3 pass through; the rest decode via libsndfile, PyAV's FFmpeg, or librosa.
export const AUDIO_ACCEPT =
  "audio/wav,audio/mpeg,audio/webm,audio/ogg,audio/opus,audio/flac,audio/mp4,audio/aac,audio/aiff,audio/x-aiff,audio/x-caf,audio/x-ms-wma,audio/amr,audio/3gpp,audio/x-matroska";
// Browsers report an empty or wrong type for several of these containers, so
// every surface that takes audio matches the name as well as the MIME.
export const AUDIO_ACCEPT_EXTENSIONS =
  ".wav,.mp3,.m4a,.m4b,.ogg,.oga,.opus,.flac,.aac,.aiff,.aif,.aifc,.caf,.wma,.amr,.mp2,.weba,.mka";
/** What claims a file as audio: the MIME list plus those extensions. Keep .3gp
 *  out of it. A recording and a clip share that extension, and the composer's
 *  audio adapter is matched before its video one, so claiming the name here
 *  would take every 3GP video as audio. */
export const AUDIO_ATTACHMENT_ACCEPT = `${AUDIO_ACCEPT},audio/x-m4a,${AUDIO_ACCEPT_EXTENSIONS}`;
/** Wider than the accept, since platforms map .3gp to video or nothing; clips are refused once
 * the tracks are read. */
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

// Keep in sync with STT_AUDIO_RAW_MAX_BYTES in the backend upload limits.
const MAX_AUDIO_SIZE_MB = 25;
export const MAX_AUDIO_SIZE = MAX_AUDIO_SIZE_MB * 1024 * 1024;
export const MAX_AUDIO_SIZE_LABEL = `${MAX_AUDIO_SIZE_MB}MB`;

export function getAudioSizeError(size: number): string | null {
  return size > MAX_AUDIO_SIZE
    ? `Audio size exceeds ${MAX_AUDIO_SIZE_LABEL} limit`
    : null;
}

// Keep in sync with _MAX_AUDIO_SECONDS in the backend inference routes.
const MAX_AUDIO_MINUTES = 30;
// The slowest speech codecs use about 600 bytes/s, so a smaller file cannot run past the limit.
const MIN_LONG_AUDIO_BYTES = MAX_AUDIO_MINUTES * 60 * 512;
const AUDIO_PROBE_TIMEOUT_MS = 2000;

/** Refuses audio the browser can tell is too long; one it cannot read is left to the server. */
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

// Keep in sync with _MAX_AUDIO_CLIPS_PER_REQUEST. MAX_AUDIO_SIZE covers all clips together.
export const MAX_AUDIO_FILES = 8;

/** MLX's audio-input path takes one, as does a spoken reply; a chat that hears clips takes several. */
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
