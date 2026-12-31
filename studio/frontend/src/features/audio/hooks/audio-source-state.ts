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
  /** `gone`: the picked sound itself is lost, not just a file refused in its place. */
  | { phase: "error"; message: string; gone?: true }
  | { phase: "expired" };

interface AudioSourceState {
  status: AudioSourceStatus;
  key: string | null;
}

type AudioSourceAction =
  | { type: "record-start"; now: number }
  | { type: "record-stop" }
  | { type: "upload-start"; name: string }
  | { type: "upload-progress"; progress: number | null }
  | { type: "upload-done"; key: string }
  | { type: "load-start"; key: string }
  | { type: "load-done" }
  | { type: "fail"; message: string; gone?: boolean }
  | { type: "expire" }
  | { type: "reset" };

export const INITIAL_AUDIO_SOURCE_STATE: AudioSourceState = {
  status: { phase: "idle" },
  key: null,
};

/** Mirrors `CONVERT_EXPIRED_DETAIL` on the server. */
export const CONVERT_EXPIRED_MESSAGE = {
  source: "This recording expired. Add it again.",
  target: "This target voice expired. Add it again.",
} as const;
export const REFERENCE_EXPIRED_MESSAGE =
  "This reference expired. Add it again.";
export const RECORDING_GONE =
  "That recording is no longer kept here. Add it again.";

export const sourceLost = (status: AudioSourceStatus) =>
  status.phase === "expired" ||
  (status.phase === "error" && status.gone === true);

/** A file refused in place of a picked one blocks nothing: the pick still runs. */
export const sourceErrorOf = (picked: object | null, status: AudioSourceStatus) =>
  status.phase === "error" && (picked === null || sourceLost(status)) ? status.message : null;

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
        key: null,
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
      return { status: { phase: "ready" }, key: action.key };
    case "load-start":
      return { status: { phase: "loading" }, key: action.key };
    case "load-done":
      return state.status.phase === "loading"
        ? { ...state, status: { phase: "ready" } }
        : state;
    case "fail":
      return {
        ...state,
        status: {
          phase: "error",
          message: action.message,
          // A refused file does not bring back a pick that was lost before it.
          ...((action.gone || sourceLost(state.status)) && { gone: true }),
        },
      };
    case "expire":
      return { status: { phase: "expired" }, key: null };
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
