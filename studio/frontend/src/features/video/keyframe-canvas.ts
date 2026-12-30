// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { VideoGenerationDefaults, VideoStatus } from "./api";

/** Log space treats 2:1 and 1:2 alike; mirrors backend first_frame_canvas. */
export function nearestPresetCanvas(
  aspectWidth: number,
  aspectHeight: number,
  presets: ReadonlyArray<readonly [number, number]>,
): [number, number] | null {
  if (aspectWidth <= 0 || aspectHeight <= 0 || presets.length === 0) return null;
  const target = Math.log(aspectWidth / aspectHeight);
  let best: readonly [number, number] | null = null;
  let bestDistance = Number.POSITIVE_INFINITY;
  for (const preset of presets) {
    if (preset[0] <= 0 || preset[1] <= 0) continue;
    const distance = Math.abs(Math.log(preset[0] / preset[1]) - target);
    if (distance < bestDistance) {
      best = preset;
      bestDistance = distance;
    }
  }
  return best ? [best[0], best[1]] : null;
}

export function matchedCanvas(
  aspectWidth: number,
  aspectHeight: number,
  defaults: VideoGenerationDefaults | null | undefined,
): [number, number] | null {
  const shortEdge = defaults?.canvas_short_edge;
  const maxPixels = defaults?.canvas_max_pixels;
  const multiple = defaults?.resolution_multiple;
  if ((!shortEdge || !maxPixels) && defaults?.canvas_from_presets) {
    return nearestPresetCanvas(aspectWidth, aspectHeight, defaults.resolution_presets ?? []);
  }
  if (!shortEdge || !maxPixels || !multiple) return null;
  if (aspectWidth <= 0 || aspectHeight <= 0) return null;
  const ratio = aspectWidth / aspectHeight;
  if (ratio < 1 / 4 || ratio > 4) return null;
  let width = ratio >= 1 ? shortEdge * ratio : shortEdge;
  let height = ratio >= 1 ? shortEdge : shortEdge / ratio;
  const area = width * height;
  if (area > maxPixels) {
    const scale = Math.sqrt(maxPixels / area);
    width *= scale;
    height *= scale;
  }
  return snapCanvasWithinCap(width, height, multiple, maxPixels);
}

/** How much wider (or narrower) a picture gets when it is stretched onto a size; 1 = its own shape. */
export function stretchFactor(
  aspect: readonly [number, number],
  size: readonly [number, number],
): number {
  const factor = size[0] / size[1] / (aspect[0] / aspect[1]);
  return Math.max(factor, 1 / factor);
}

const KEPT_SHAPE = 1.03;

/** The picture's shape at the pixel count of the chosen size, so the clip takes as long as before. */
export function matchedCanvasAtSize(
  aspectWidth: number,
  aspectHeight: number,
  defaults: VideoGenerationDefaults | null | undefined,
  chosen: readonly [number, number],
): [number, number] | null {
  const full = matchedCanvas(aspectWidth, aspectHeight, defaults);
  const pixels = chosen[0] * chosen[1];
  const multiple = defaults?.resolution_multiple;
  if (!full || !multiple || !defaults?.keyframe_keeps_canvas || full[0] * full[1] <= pixels) return full;
  const aspect = [aspectWidth, aspectHeight] as const;
  if (stretchFactor(aspect, chosen) <= KEPT_SHAPE) return [chosen[0], chosen[1]];
  const width = Math.sqrt((pixels * aspectWidth) / aspectHeight);
  const steps = (value: number) => [Math.floor(value / multiple), Math.ceil(value / multiple)].map((n) => n * multiple);
  const min = defaults.custom_size_min_pixels ?? 0;
  const max = defaults.custom_size_max_pixels ?? full[0] * full[1];
  const maxAspect = defaults.custom_size_max_aspect ?? 4;
  let best = full;
  let bestStretch = Number.POSITIVE_INFINITY;
  for (const w of steps(width)) {
    for (const h of steps(pixels / width)) {
      const stretch = stretchFactor(aspect, [w, h]);
      if (w * h < min || w * h > max || Math.max(w / h, h / w) > maxAspect || stretch >= bestStretch) continue;
      best = [w, h];
      bestStretch = stretch;
    }
  }
  return best;
}

/** Mirrors the backend's snap_canvas_within_cap. */
export function snapCanvasWithinCap(
  width: number,
  height: number,
  multiple: number,
  maxPixels: number,
): [number, number] {
  const down = (value: number) => Math.max(multiple, Math.floor(value / multiple) * multiple);
  const near = (value: number) => Math.max(multiple, Math.floor(value / multiple + 0.5) * multiple);
  const w = near(width);
  const h = near(height);
  if (w * h <= maxPixels) return [w, h];
  const target = Math.log(width / height);
  const fits = (
    [
      [down(width), h],
      [w, down(height)],
      [down(width), down(height)],
    ] as [number, number][]
  ).filter(([cw, ch]) => cw * ch <= maxPixels);
  if (fits.length === 0) return [down(width), down(height)];
  let best = fits[0];
  for (const candidate of fits.slice(1)) {
    const area = candidate[0] * candidate[1];
    const bestArea = best[0] * best[1];
    const distance = Math.abs(Math.log(candidate[0] / candidate[1]) - target);
    const bestDistance = Math.abs(Math.log(best[0] / best[1]) - target);
    if (area > bestArea || (area === bestArea && distance < bestDistance)) best = candidate;
  }
  return best;
}

export function defaultVideoResolution(
  defaults: Pick<VideoGenerationDefaults, "default_resolution"> | null | undefined,
  presets: ReadonlyArray<readonly [number, number]>,
): [number, number] | null {
  const wanted = defaults?.default_resolution;
  if (wanted && presets.some(([w, h]) => w === wanted[0] && h === wanted[1])) {
    return [wanted[0], wanted[1]];
  }
  return presets[0] ? [presets[0][0], presets[0][1]] : null;
}

/** With no declared size, keep a held preset (null), else the first. */
export function familyFirstRenderResolution(
  defaults: Pick<VideoGenerationDefaults, "default_resolution"> | null | undefined,
  presets: ReadonlyArray<readonly [number, number]>,
  held?: readonly [number, number] | null,
): [number, number] | null {
  const isPreset = (size: readonly [number, number]) =>
    presets.some(([w, h]) => w === size[0] && h === size[1]);
  const wanted = defaults?.default_resolution;
  if (wanted && isPreset(wanted)) return [wanted[0], wanted[1]];
  const first = presets[0];
  if (held && first && !isPreset(held)) return [first[0], first[1]];
  return null;
}

export function keyframeSelectsMatchSource(
  defaults:
    | Pick<VideoGenerationDefaults, "keyframe_keeps_canvas" | "keyframe_match_source">
    | null
    | undefined,
): boolean {
  return defaults?.keyframe_match_source ?? defaults?.keyframe_keeps_canvas !== true;
}

/** True where the model takes its size from the picture and this shape is outside what it can take. */
export function pictureShapeRefused(
  aspect: readonly [number, number] | null | undefined,
  defaults: VideoGenerationDefaults | null | undefined,
): boolean {
  if (!aspect || !defaults || defaults.canvas_from_presets || defaults.keyframe_keeps_canvas) return false;
  return matchedCanvas(aspect[0], aspect[1], defaults) === null;
}

export function requestCanvas(
  sourceSized: boolean,
  matched: readonly [number, number] | null,
  chosen: readonly [number, number],
  keepsCanvas: boolean,
): { width: number | undefined; height: number | undefined } {
  if (!sourceSized) return { width: chosen[0], height: chosen[1] };
  if (keepsCanvas && matched) return { width: matched[0], height: matched[1] };
  return { width: undefined, height: undefined };
}

/** Older supports_keyframes means first and last frame. */
export function keyframeSupport(
  status: Pick<VideoStatus, "supports_keyframes" | "supports_first_frame" | "supports_last_frame">
    | null
    | undefined,
): { first: boolean; last: boolean } {
  const legacy = status?.supports_keyframes === true;
  return {
    first: typeof status?.supports_first_frame === "boolean" ? status.supports_first_frame : legacy,
    last: typeof status?.supports_last_frame === "boolean" ? status.supports_last_frame : legacy,
  };
}
