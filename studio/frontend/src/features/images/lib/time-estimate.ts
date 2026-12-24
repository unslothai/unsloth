// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GalleryImage } from "../api";

export interface PlannedRun {
  width: number;
  height: number;
  steps: number;
  batch: number;
  runs: number;
  workflow: string;
}

// Beyond this the fixed costs (text encoder, VAE) make a scaled time too wrong to show.
const MAX_SCALE = 6;
const RECENT = 5;

const work = (r: { width: number; height: number; steps: number }, count: number) =>
  r.width * r.height * Math.max(1, r.steps) * Math.max(1, count);

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function estimateSeconds(plan: PlannedRun, history: readonly GalleryImage[], connected: boolean): number | null {
  const comparable = history.filter(
    (r) =>
      typeof r.generation_seconds === "number" &&
      r.generation_seconds > 0 &&
      !r.warmup_render &&
      !r.hires_scale &&
      !r.detailer &&
      !r.xy_grid &&
      (r.workflow ?? "txt2img") === plan.workflow,
  );
  if (connected) {
    const recent = comparable.slice(0, RECENT).map((r) => r.generation_seconds as number);
    return recent.length > 0 ? median(recent) * plan.runs : null;
  }
  const target = work(plan, plan.batch);
  const scaled = comparable
    .map((r) => ({
      seconds: r.generation_seconds as number,
      scale: target / work(r, r.generation_count ?? r.batch_size ?? 1),
    }))
    .filter((r) => r.scale <= MAX_SCALE && r.scale >= 1 / MAX_SCALE);
  if (scaled.length === 0) return null;
  const exact = scaled.filter((r) => r.scale === 1).slice(0, RECENT);
  if (exact.length > 0) return median(exact.map((r) => r.seconds)) * plan.runs;
  const closest = scaled.reduce((a, b) => (Math.abs(Math.log(b.scale)) < Math.abs(Math.log(a.scale)) ? b : a));
  return closest.seconds * closest.scale * plan.runs;
}

export function estimateLabel(seconds: number): string {
  if (seconds < 1) return "About 1 s";
  if (seconds < 60) return `About ${Math.round(seconds)} s`;
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round((seconds % 60) / 10) * 10;
  if (minutes >= 10) return `About ${Math.round(seconds / 60)} min`;
  return rest === 60 ? `About ${minutes + 1} min` : rest ? `About ${minutes} min ${rest} s` : `About ${minutes} min`;
}
