// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type VideoSampler = "unipc" | "euler";

export const VIDEO_SAMPLER_LABELS: Record<VideoSampler, string> = { unipc: "UniPC", euler: "Euler" };

const isVideoSampler = (value: unknown): value is VideoSampler => value === "unipc" || value === "euler";

interface SavedClip {
  sampler?: string | null;
  model_kind?: string | null;
  model?: string | null;
  gguf_filename?: string | null;
  conditioning?: string | null;
  prompt?: string | null;
  negative_prompt?: string | null;
  seed?: number | null;
  steps?: number | null;
  guidance?: number | null;
  num_frames?: number | null;
  width?: number | null;
  height?: number | null;
  flow_shift?: number | null;
}

interface ClipRequest {
  prompt: string;
  negative_prompt?: string;
  seed?: number;
  steps?: number;
  guidance?: number;
  num_frames?: number;
  width?: number;
  height?: number;
  flow_shift?: number;
  first_frame?: string;
  last_frame?: string;
}

/** The sampler a saved clip was made with; null when it had none to choose. */
export function clipSampler(clip: SavedClip): VideoSampler | null {
  if (isVideoSampler(clip.sampler)) return clip.sampler;
  // Wan clips from before the entry existed were made with Euler.
  const wan = /wan/i.test(`${clip.model ?? ""} ${clip.gguf_filename ?? ""}`);
  return clip.model_kind === "gguf" && wan ? "euler" : null;
}

const SAME = ["seed", "steps", "guidance", "num_frames", "width", "height"] as const;

/** A restored clip that is made again unchanged keeps its sampler; any other clip leaves the choice to Studio. */
export function samplerToSend(
  clip: SavedClip | null,
  request: ClipRequest,
  defaultFlowShift: number | null = null,
): VideoSampler | undefined {
  if (!clip) return undefined;
  const text = (value: string | null | undefined) => (value ?? "").trim();
  const start = clip.conditioning === "i2va" || clip.conditioning === "fl2va";
  const end = clip.conditioning === "l2va" || clip.conditioning === "fl2va";
  const same =
    text(clip.prompt) === text(request.prompt) &&
    text(clip.negative_prompt) === text(request.negative_prompt) &&
    SAME.every((key) => clip[key] === request[key]) &&
    // A request leaves out the default shift, a clip records it.
    (clip.flow_shift ?? defaultFlowShift) === (request.flow_shift ?? defaultFlowShift) &&
    start === Boolean(request.first_frame) &&
    end === Boolean(request.last_frame);
  return same ? (clipSampler(clip) ?? undefined) : undefined;
}
