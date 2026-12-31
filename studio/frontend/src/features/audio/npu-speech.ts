// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// No app imports: node tests.

/** FastFlowLM's build of Qwen3-ASR; the backend's NPU_STT_MODEL. */
export const NPU_STT_MODEL = "FastFlowLM/Qwen3-ASR-1.7B-NPU2";
export const NPU_STT_MODEL_NAME = "Qwen3-ASR 1.7B (NPU)";
export const NPU_STT_MODEL_BYTES = 3_915_438_851;

export function isNpuSttModel(id: string): boolean {
  return id.trim().toLowerCase() === NPU_STT_MODEL.toLowerCase();
}

/** Empty unless this computer has a supported NPU that is turned on. */
export function npuSttModels(status: {
  npu?: { available?: boolean | null; models?: readonly string[] };
}): readonly string[] {
  return status.npu?.available ? (status.npu.models ?? []) : [];
}

/** Qwen3-TTS on the NPU; the backend's NPU_TTS_AUDIO_TYPE. */
export const NPU_TTS_AUDIO_TYPE = "npu_tts";

export interface NpuTtsModel {
  id: string;
  name: string;
  bytes: number;
  tool: "speak" | "clone";
  downloadId: string;
}

const NPU_TTS_MODELS: readonly NpuTtsModel[] = [
  {
    id: "FastFlowLM/Qwen3-TTS-12Hz-1.7B-CustomVoice-NPU2",
    name: "Qwen3-TTS 1.7B CustomVoice (NPU)",
    bytes: 2_712_753_112,
    tool: "speak",
    downloadId: "qwen3-tts-1.7b-customvoice-FLM",
  },
  {
    id: "FastFlowLM/Qwen3-TTS-12Hz-1.7B-Base-NPU2",
    name: "Qwen3-TTS 1.7B Base (NPU)",
    bytes: 2_736_764_220,
    tool: "clone",
    downloadId: "qwen3-tts-1.7b-base-FLM",
  },
];

export function npuTtsModelFor(id: string | null | undefined): NpuTtsModel | null {
  const wanted = id?.trim().toLowerCase();
  return NPU_TTS_MODELS.find((model) => model.id.toLowerCase() === wanted) ?? null;
}

export function npuTtsForDownload(downloadId: string): NpuTtsModel | undefined {
  return NPU_TTS_MODELS.find((model) => model.downloadId === downloadId);
}

/** Listed only while this computer has a supported NPU that is turned on. */
export type NpuTtsListing = readonly { id: string; downloaded: boolean }[];

export function npuTtsDownloaded(listing: NpuTtsListing | undefined, id: string): boolean {
  const wanted = id.toLowerCase();
  return listing?.some((row) => row.downloaded && row.id.toLowerCase() === wanted) === true;
}

export function npuTtsRows(listing: NpuTtsListing | undefined, tool: string): NpuTtsModel[] {
  return (listing ?? [])
    .map(({ id }) => npuTtsModelFor(id))
    .filter((model): model is NpuTtsModel => model?.tool === tool);
}
