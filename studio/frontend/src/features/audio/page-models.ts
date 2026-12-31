// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isAudioRuntimeGguf, workflowOfTool } from "./audio-cpp-catalog";
import { macTtsCatalogChoiceIsRunnable } from "./catalog";
import { CONVERT_MODEL_ORDER } from "./convert-policy";
import {
  type AudioModelRow,
  type AudioTool,
  type AudioToolCatalog,
  catalogKey,
  servesTool,
} from "./model-tools";
import type { AudioWorkflowId } from "./workflows";

export type PageModelRow = AudioModelRow;

export interface PageModelPrefs {
  isMac: boolean;
  catalog?: AudioToolCatalog;
}

export const PAGE_ORDER: Partial<Record<AudioWorkflowId, readonly string[]>> = {
  clone: ["Ming-3.0-TTS-0.5B-GGUF", "VoxCPM2-GGUF", "Qwen3-TTS-12Hz-0.6B-Base-GGUF"],
  convert: CONVERT_MODEL_ORDER,
  edit: ["DotTTS-Edit-GGUF", "Vevo2-GGUF", "FireRedAudio-GGUF"],
  separate: [
    "HTDemucs-GGUF",
    "BS-RoFormer-ep368-GGUF",
    "HTDemucs-6stems-GGUF",
    "Mel-Band-RoFormer-GGUF",
    "voice-isolator-GGUF",
    "Sidon-GGUF",
    "Apollo-GGUF",
    "UniverSR-GGUF",
    "AudioSR-GGUF",
    "MossFormer2-GGUF",
    "TF-GridNet-GGUF",
  ],
};

export function rowOnPage(
  tool: AudioTool,
  row: PageModelRow,
  prefs: PageModelPrefs,
): boolean {
  return (
    servesTool(row, tool, prefs.catalog) &&
    (tool === "transcribe" || !prefs.isMac || runsOnMac(row, prefs))
  );
}

export function runsOnMac(row: PageModelRow, prefs: PageModelPrefs): boolean {
  return (
    macTtsCatalogChoiceIsRunnable(row.id) ||
    isAudioRuntimeGguf(row.id, row.audioType) ||
    prefs.catalog?.has(catalogKey(row.id)) === true
  );
}

function rankIn(order: readonly string[], id: string): number {
  const index = order.findIndex((name) => id.endsWith(`/${name}`));
  return index === -1 ? order.length : index;
}

export function pageModels<T extends PageModelRow>(
  tool: AudioTool,
  rows: readonly T[],
  prefs: PageModelPrefs,
): T[] {
  const order = PAGE_ORDER[workflowOfTool(tool)] ?? [];
  return rows
    .filter((row) => rowOnPage(tool, row, prefs))
    .map((row, index) => ({ row, index }))
    .sort((a, b) => rankIn(order, a.row.id) - rankIn(order, b.row.id) || a.index - b.index)
    .map(({ row }) => row);
}

const GGUF_SUFFIX = /-GGUF$/i;

export function pickLabel(name: string): string {
  return name.replace(GGUF_SUFFIX, "");
}
