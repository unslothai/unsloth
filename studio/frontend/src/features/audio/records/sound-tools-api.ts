// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InferenceStatusResponse } from "@/features/chat";
import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type { AudioGalleryClip } from "../api";

const ROOT = "/api/inference/audio";

export type SoundFormat = "wav" | "mp3" | "flac" | "opus" | "aac";
export type SoundEffect = "phone" | "radio" | "room" | "hall" | "far" | "warm";
export type Background = "rain" | "cafe" | "hum";

export interface SoundChange {
  start_s?: number;
  end_s?: number;
  fade_in_s?: number;
  fade_out_s?: number;
  effect?: SoundEffect;
  amount?: number;
  background?: Background;
  background_level?: number;
}

export interface JoinLine {
  clip_id: string;
  text: string;
  speaker?: string | null;
  voice?: string | null;
  voice_id?: string;
  gap_s?: number;
}

export interface Pronunciation {
  word: string;
  say: string;
}

async function ask(
  path: string,
  init?: { method: string; body?: unknown; signal?: AbortSignal },
) {
  const response = await authFetch(
    `${ROOT}${path}`,
    init && {
      method: init.method,
      headers: { "Content-Type": "application/json" },
      body: init.body === undefined ? undefined : JSON.stringify(init.body),
      signal: init.signal,
    },
  );
  if (!response.ok) throw new Error(await readFastApiError(response));
  return response;
}

let formats: Promise<SoundFormat[]> | null = null;
export function soundFormats(): Promise<SoundFormat[]> {
  formats ??= ask("/formats")
    .then((response) => response.json() as Promise<{ formats: SoundFormat[] }>)
    .then((found) => found.formats)
    .catch(() => {
      formats = null;
      return ["wav"] as SoundFormat[];
    });
  return formats;
}

const clipPath = (id: string) => `/gallery/${encodeURIComponent(id)}`;

export const clipAs = (id: string, format: SoundFormat): Promise<Blob> =>
  ask(`${clipPath(id)}/download?format=${format}`).then((response) =>
    response.blob(),
  );

export const changeSound = (
  id: string,
  change: SoundChange,
): Promise<AudioGalleryClip> =>
  ask(`${clipPath(id)}/process`, { method: "POST", body: change }).then((r) =>
    r.json(),
  );

export const previewSound = (
  id: string,
  change: SoundChange,
  signal?: AbortSignal,
): Promise<Blob> =>
  ask(`${clipPath(id)}/process/preview`, {
    method: "POST",
    body: change,
    signal,
  }).then((r) => r.blob());

export const joinClips = (body: {
  lines: JoinLine[];
  title?: string;
  prompt: string;
  keep_parts?: boolean;
  kind: "story" | "talk" | "long";
}): Promise<AudioGalleryClip> =>
  ask("/gallery/join", { method: "POST", body }).then((r) => r.json());

export type AudioModelOptions = Pick<
  InferenceStatusResponse,
  | "active_model"
  | "audio_type"
  | "audio_family"
  | "audio_workflows"
  | "audio_options"
  | "audio_options_by_workflow"
  | "audio_request_inputs"
  | "audio_required_inputs"
  | "audio_reference_text"
  | "audio_convert"
  | "audio_music"
  | "audio_clone"
>;

export const readModelOptions = (model: string): Promise<AudioModelOptions> =>
  ask(`/model-options?model=${encodeURIComponent(model)}`).then(
    (r) => r.json() as Promise<AudioModelOptions>,
  );

export const readPronunciations = (): Promise<Pronunciation[]> =>
  ask("/pronunciations")
    .then((r) => r.json() as Promise<{ entries: Pronunciation[] }>)
    .then(({ entries }) => entries);

export const savePronunciations = (
  entries: Pronunciation[],
): Promise<Pronunciation[]> =>
  ask("/pronunciations", { method: "PUT", body: { entries } })
    .then((r) => r.json() as Promise<{ entries: Pronunciation[] }>)
    .then((saved) => saved.entries);
