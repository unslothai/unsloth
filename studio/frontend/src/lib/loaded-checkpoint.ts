// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A loaded model's status, or the recipe of a clip. */
export interface ModelRun {
  h3_task?: string | null;
  conditioning?: string | null;
}

export type H3Mode = "fl2va" | "ref2va";

const H3_MODES: Record<string, H3Mode> = {
  t2va: "fl2va",
  i2va: "fl2va",
  l2va: "fl2va",
  fl2va: "fl2va",
  ref2va: "ref2va",
};

export const H3_MODE_NAMES: Record<H3Mode, string> = {
  fl2va: "Text / frames to video",
  ref2va: "Reference to video",
};

const PRECISION =
  /[-_.]?(?:ud-)?(?:i?q\d+(?:_(?:k|\d+|xxs|xs|xl|s|m|l|nl))*|p?tq\d+_\d+|(?:mx|nv)fp\d+|fp\d+|int[48]|bf16|f16|f32)(?:[-_]?(?:e4m3fn|scaled|mixed|convrot))*(?:-\d+(?:\.\d+)?bpw)?(?=[-_./]|$)/g;

/** The MiniMax-H3 mode a model runs, or that made a clip. Only meaningful for that family. */
export function h3ModeOf(run: ModelRun): H3Mode | null {
  return H3_MODES[(run.h3_task ?? run.conditioning ?? "").trim().toLowerCase()] ?? null;
}

/** Whether both modes are known and differ: one MiniMax-H3 repository holds two models. */
export function otherH3Mode(recipe: ModelRun, loadedTask: string | null | undefined): boolean {
  const loaded = loadedTask ? h3ModeOf({ h3_task: loadedTask }) : null;
  const made = h3ModeOf(recipe);
  return loaded !== null && made !== null && loaded !== made;
}

/** One key per model, whatever its precision: the repository, the checkpoint in it and the MiniMax-H3 mode. */
export function loadedCheckpointKey(
  status:
    | { loaded?: boolean; repo_id?: string | null; gguf_filename?: string | null; h3_task?: string | null }
    | null
    | undefined,
): string {
  if (!status?.loaded) return "";
  const file = (status.gguf_filename ?? "").replace(/\\/g, "/").toLowerCase();
  const checkpoint = file
    .replace(/\.(?:gguf|safetensors|sft)$/, "")
    .replace(/-\d{3,}-of-\d{3,}$/, "")
    .replace(PRECISION, "")
    .replace(/^\/+/, "");
  return [(status.repo_id ?? "").toLowerCase(), checkpoint, status.h3_task ?? ""].join("|");
}
