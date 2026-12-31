// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export {
  isNpuModelId,
  isNpuOnnxModel,
  NPU_MODEL_PREFIX,
  NPU_ONNX_RECIPE,
  type NpuDownloadPhase,
  type NpuLocalModel,
  type NpuModel,
  type NpuStatus,
  npuCapabilities,
  npuContextLabel,
  npuDeleteDescription,
  npuDownloadLabel,
  npuEngineLabel,
  npuReadmeNote,
  npuMemoryTag,
  npuMemoryWarning,
  npuResumeLabel,
  npuRowDetails,
  npuRowsFor,
  npuRowTooltip,
  npuSizeLabel,
} from "./api";
export {
  NPU_CATALOG_TAG,
  NPU_TAG_TEXT,
  type NpuCompat,
  type NpuFit,
  type NpuTag,
  npuFit,
} from "./compat";
export {
  npuDisplayName,
  npuDisplayNameOf,
  npuRepoLabel,
} from "./display-name";
export {
  cancelNpuDownload,
  followNpuDownload,
  refreshNpuModels,
  useNpuCatalogStore,
} from "./npu-catalog-store";
export { NpuSetupNotice } from "./npu-setup-notice";
export { npuEngineVersions, npuVersionTag } from "./runtime-versions";
export {
  type NpuCatalog,
  type NpuPickerSource,
  useNpuCatalog,
} from "./use-npu-catalog";
export {
  npuDisplayNameNow,
  useNpuDisplayName,
  useNpuDisplayNames,
} from "./use-npu-display-name";
export { useNpuCompat } from "./use-npu-compat";
export { refreshNpuStatus, useNpuStatus } from "./use-npu-status";
