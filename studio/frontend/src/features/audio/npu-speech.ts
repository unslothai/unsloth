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
