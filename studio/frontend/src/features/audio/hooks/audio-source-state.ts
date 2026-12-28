// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// No app imports, for node tests.

import { AUDIO_INPUT_MAX_BYTES } from "../audio-run-request";

export type AudioSourceStatus =
  | { phase: "idle" }
  | { phase: "recording"; startedAt: number }
  | { phase: "uploading"; name: string; progress: number | null }
  | { phase: "loading" }
  | { phase: "ready" }
  | { phase: "error"; message: string }
  | { phase: "expired" };

interface AudioSourcePreview {
  key: string | null;
  /** Local key of the just-uploaded file, so its late decode still lands. */
  localKey?: string | null;
  peaks: number[] | null;
  durationS: number | null;
  url: string | null;
}

interface AudioSourceState {
  status: AudioSourceStatus;
  preview: AudioSourcePreview;
}

type AudioSourceAction =
  | { type: "record-start"; now: number }
  | { type: "record-stop" }
  | { type: "upload-start"; name: string; key: string }
  | { type: "upload-progress"; progress: number | null }
  | { type: "upload-done"; key: string }
  | { type: "load-start"; key: string }
  | { type: "load-done" }
  | {
      type: "preview";
      key: string;
      peaks: number[] | null;
      durationS: number | null;
      url: string | null;
    }
  | { type: "link"; key: string; url: string | null }
  | { type: "fail"; message: string }
  | { type: "expire" }
  | { type: "reset" };

const EMPTY_PREVIEW: AudioSourcePreview = {
  key: null,
  peaks: null,
  durationS: null,
  url: null,
};

export const INITIAL_AUDIO_SOURCE_STATE: AudioSourceState = {
  status: { phase: "idle" },
  preview: EMPTY_PREVIEW,
};

/** Mirrors `CONVERT_EXPIRED_DETAIL` on the server. */
export const CONVERT_EXPIRED_MESSAGE = {
  source: "This recording expired. Add it again.",
  target: "This target voice expired. Add it again.",
} as const;
/** The server's words for it; people see `RECORDING_GONE`. */
export const REFERENCE_EXPIRED_MESSAGE =
  "This reference expired. Add it again.";
export const RECORDING_GONE =
  "That recording is no longer kept here. Add it again.";

export function audioSourceReducer(
  state: AudioSourceState,
  action: AudioSourceAction,
): AudioSourceState {
  switch (action.type) {
    case "record-start":
      return {
        ...state,
        status: { phase: "recording", startedAt: action.now },
      };
    case "record-stop":
      return state.status.phase === "recording"
        ? { ...state, status: { phase: "idle" } }
        : state;
    case "upload-start":
      return {
        status: { phase: "uploading", name: action.name, progress: 0 },
        preview: { ...EMPTY_PREVIEW, key: action.key },
      };
    case "upload-progress":
      if (state.status.phase !== "uploading") return state;
      return {
        ...state,
        status: {
          ...state.status,
          progress:
            action.progress === null
              ? null
              : Math.min(1, Math.max(0, action.progress)),
        },
      };
    case "upload-done":
      return {
        status: { phase: "ready" },
        preview: {
          ...state.preview,
          key: action.key,
          localKey: state.preview.key?.startsWith("local:")
            ? state.preview.key
            : null,
        },
      };
    case "load-start":
      return {
        status: { phase: "loading" },
        preview: { ...EMPTY_PREVIEW, key: action.key },
      };
    case "load-done":
      return state.status.phase === "loading"
        ? { ...state, status: { phase: "ready" } }
        : state;
    case "preview":
      if (
        state.preview.key !== action.key &&
        state.preview.localKey !== action.key
      )
        return state;
      return {
        ...state,
        preview: {
          ...state.preview,
          peaks: action.peaks,
          durationS: action.durationS ?? state.preview.durationS,
          url: action.url ?? state.preview.url,
        },
      };
    case "link":
      return state.preview.key === action.key
        ? { ...state, preview: { ...state.preview, url: action.url } }
        : state;
    case "fail":
      return { ...state, status: { phase: "error", message: action.message } };
    case "expire":
      return { status: { phase: "expired" }, preview: EMPTY_PREVIEW };
    case "reset":
      return INITIAL_AUDIO_SOURCE_STATE;
    default:
      return state;
  }
}

/** `maxBytes` null: the server takes any size. */
export function audioFileProblem(
  file: {
    size: number;
    type?: string;
    name?: string;
  },
  maxBytes: number | null = AUDIO_INPUT_MAX_BYTES,
): string | null {
  if (file.size <= 0) return "This file is empty.";
  if (maxBytes !== null && file.size > maxBytes)
    return `Audio is too large. Keep it under ${Math.floor(maxBytes / 2 ** 20)} MB.`;
  const type = file.type ?? "";
  const name = (file.name ?? "").toLowerCase();
  if (
    type &&
    !type.startsWith("audio/") &&
    !type.startsWith("video/") &&
    type !== "application/octet-stream" &&
    !/\.(wav|mp3|flac|ogg|oga|opus|m4a|aac|webm|mp4)$/.test(name)
  ) {
    return "This is not an audio file. Pick a WAV, MP3, FLAC, OGG or M4A file.";
  }
  return null;
}

export function micAudioConstraints(
  deviceId: string | null | undefined,
): MediaTrackConstraints {
  const base = { echoCancellation: true, noiseSuppression: true };
  return deviceId && deviceId !== "default"
    ? { ...base, deviceId: { exact: deviceId } }
    : base;
}

export function micErrorMessage(error: unknown, desktop: boolean): string {
  const name =
    error && typeof error === "object" && "name" in error
      ? (error as { name?: unknown }).name
      : undefined;
  if (name === "NotAllowedError" || name === "SecurityError") {
    // The desktop WebView has no site-permission UI, so Settings is the only way back.
    return desktop
      ? "Microphone access is blocked. Open Settings > Voice and click Allow microphone, or upload a file instead."
      : "Microphone access is blocked. Allow it for this page, or upload a file instead.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No microphone was found. Connect one, or upload a file instead.";
  }
  if (name === "NotReadableError" || name === "AbortError") {
    return "The microphone is in use or unavailable. Try again, or upload a file instead.";
  }
  return "Could not use the microphone. Allow access, or upload a file instead.";
}
