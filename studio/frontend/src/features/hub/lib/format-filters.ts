// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getHubSource } from "../../../lib/hf-endpoint.ts";
import { isGgufLike } from "./model-identifiers.ts";

export type FormatFilterModelFormat =
  | "gguf"
  | "safetensors"
  | "adapter"
  | "checkpoint"
  | "mlx"
  | "unknown";

export type FormatFilterValue =
  | "all"
  | "recommended"
  | "gguf"
  | "checkpoint"
  | "mlx"
  | "npu"
  | "unsloth";

export function matchesFormat(
  modelFormat: boolean | FormatFilterModelFormat | null | undefined,
  formatFilter: FormatFilterValue,
): boolean {
  if (formatFilter === "all") return true;
  const normalized =
    typeof modelFormat === "boolean"
      ? modelFormat
        ? "gguf"
        : "safetensors"
      : modelFormat;
  // Recommended's FP8 / NVFP4 checkpoints need the repo id: see matchesRecommended.
  if (formatFilter === "gguf" || formatFilter === "recommended") {
    return normalized === "gguf";
  }
  if (formatFilter === "mlx") return normalized === "mlx";
  if (formatFilter === "npu") return false;
  // Where a model came from, not its format: the On Device list checks the row's source.
  if (formatFilter === "unsloth") return false;
  return normalized === "safetensors" || normalized === "checkpoint";
}

// Mirrors the backend's looks_like_mlx_repo.
const MLX_NAME_RE = /(?:^|[-_.])mlx(?:$|[-_.])/i;
const MLX_OWNER_PREFIX = "mlx-community/";
// Callers pass a filesystem path, which may be Windows.
const PATH_SEP_RE = /[\\/]/;

/** The model card's own marking. The Hub never inspects weights, so many MLX uploads lack it. */
export function hasMlxCardTag(model: {
  tags?: readonly string[] | null;
  libraryName?: string | null;
}): boolean {
  return (
    model.libraryName?.toLowerCase() === "mlx" ||
    Boolean(model.tags?.some((tag) => tag.toLowerCase() === "mlx"))
  );
}

/** MLX by name, or by `hintedIsMlx` (pass hasMlxCardTag); either alone misses real MLX repos. */
export function isMlxId(id: string, hintedIsMlx?: boolean): boolean {
  if (hintedIsMlx) return true;
  const trimmed = id.trim();
  if (trimmed.toLowerCase().startsWith(MLX_OWNER_PREFIX)) return true;
  const leaf = trimmed.split(PATH_SEP_RE).filter(Boolean).at(-1) ?? trimmed;
  return MLX_NAME_RE.test(leaf);
}

export function cachedRepoIsMlx(repo: {
  repo_id: string;
  tags?: readonly string[] | null;
  library_name?: string | null;
}): boolean {
  return isMlxId(
    repo.repo_id,
    hasMlxCardTag({ tags: repo.tags, libraryName: repo.library_name }),
  );
}

export function namedOrTaggedMlx(model: {
  names: readonly string[];
  tags?: readonly string[] | null;
  libraryName?: string | null;
  omlx?: boolean;
}): boolean {
  return (
    hasMlxCardTag(model) ||
    Boolean(model.omlx) ||
    model.names.some((name) => isMlxId(name))
  );
}

export function localRowIsMlx(row: {
  id: string;
  display_name?: string | null;
  model_id?: string | null;
  path?: string | null;
  source?: string | null;
}): boolean {
  return namedOrTaggedMlx({
    names: [row.id, row.display_name ?? "", row.model_id ?? "", row.path ?? ""],
    omlx: row.source === "omlx",
  });
}

export function detectResultFormat(result: {
  id: string;
  isGguf: boolean;
  tags?: string[];
  libraryName?: string;
}): FormatFilterModelFormat {
  if (result.isGguf) return "gguf";
  if (isMlxId(result.id, hasMlxCardTag(result))) return "mlx";
  return "safetensors";
}

// Strictest first: a mixed "NVFP4-FP8" checkpoint still holds NVFP4 weights and needs Blackwell.
const CHECKPOINT_QUANT_NAME: ReadonlyArray<readonly [string, RegExp]> = [
  ["nvfp4", /(?:^|[-_/.])nvfp4(?:[-_/.]|$)/i],
  ["fp8", /(?:^|[-_/.])fp8(?:[-_/.]|$)/i],
  ["exl3", /(?:^|[-_/.])exl3(?:[-_/.]|$)/i],
];
// A second quant token (an FP8 base re-quantized to GPTQ / IQ4 / MXFP4) means the repo is not an FP8 checkpoint.
const OTHER_QUANT_NAME =
  /(?:^|[-_/.])(?:gptq|awq|exl2|mxfp4|int4|int8|w4a16|w8a16|bnb|iq\d\w*|q\d_\w+)(?:[-_/.]|$)/i;
const OTHER_QUANT_METHOD = new Set([
  "gptq",
  "awq",
  "exl2",
  "aqlm",
  "hqq",
  "quanto",
  "bitsandbytes",
]);

/** The prequantized checkpoint format ("fp8" / "nvfp4" / "exl3") a non-GGUF repo ships, from its name or
 *  quant config, or null. */
export function checkpointQuantFormat(result: {
  id: string;
  isGguf: boolean;
  quantMethod?: string;
}): string | null {
  if (result.isGguf || OTHER_QUANT_NAME.test(result.id)) return null;
  if (OTHER_QUANT_METHOD.has(result.quantMethod?.toLowerCase() ?? ""))
    return null;
  for (const [format, pattern] of CHECKPOINT_QUANT_NAME) {
    if (pattern.test(result.id)) return format;
  }
  const method = result.quantMethod?.toLowerCase();
  return method === "fp8" || method === "exl3" ? method : null;
}

/** True for an FP8 checkpoint on a host whose torch build runs per-channel (row-wise scaled) FP8 only by
 *  dequantizing to 16-bit (`checkpoint_quant_dequant_only` from /api/system). It still loads; block-scaled FP8
 *  keeps its own GEMM, so the note is worded as conditional on the checkpoint's scaling. */
export function fp8MayRunDequantized(
  result: { id: string; isGguf: boolean; quantMethod?: string },
  checkpointQuantDequantOnly: readonly string[] | undefined,
): boolean {
  return (
    (checkpointQuantDequantOnly ?? []).includes("fp8_rowwise") &&
    checkpointQuantFormat(result) === "fp8"
  );
}

/** Recommended: every GGUF, plus FP8 / NVFP4 checkpoints only where every GPU runs them natively. */
export function matchesRecommended(
  result: { id: string; isGguf: boolean; quantMethod?: string },
  checkpointQuantFormats: readonly string[],
): boolean {
  if (result.isGguf) return true;
  const format = checkpointQuantFormat(result);
  return format !== null && checkpointQuantFormats.includes(format);
}

/** MLX weights named for their quant (UD-MLX-NVFP4) run only on an MLX host, never as an NVFP4 checkpoint. */
export function runsRecommendedFormat(
  result: {
    id: string;
    isGguf: boolean;
    quantMethod?: string;
    tags?: readonly string[];
    libraryName?: string | null;
  },
  checkpointQuantFormats: readonly string[],
  runsMlx: boolean,
  loadsCpuCheckpoints = false,
): boolean {
  if (!result.isGguf && isMlxId(result.id, hasMlxCardTag(result))) {
    return runsMlx;
  }
  return (
    matchesRecommended(result, checkpointQuantFormats) ||
    (loadsCpuCheckpoints && !result.isGguf && loadsOnTorchCpu(result))
  );
}

const BNB_NAME = /(?:^|[-_/.])bnb(?:[-_/.]|$)/i;

export function loadsOnTorchCpu(result: {
  id: string;
  isGguf: boolean;
  quantMethod?: string;
}): boolean {
  const method = result.quantMethod?.toLowerCase() ?? "";
  if (BNB_NAME.test(result.id) || method === "bitsandbytes") return true;
  return (
    checkpointQuantFormat(result) === null &&
    !OTHER_QUANT_NAME.test(result.id) &&
    !OTHER_QUANT_METHOD.has(method)
  );
}

/** Recommended for an image / video model: also full-precision checkpoints, since diffusers repos are the main way to run them. */
export function matchesRecommendedDiffusion(
  result: { id: string; isGguf: boolean; quantMethod?: string },
  checkpointQuantFormats: readonly string[],
): boolean {
  return (
    matchesRecommended(result, checkpointQuantFormats) ||
    checkpointQuantFormat(result) === null
  );
}

// Unsloth's own non-GGUF uploads only; other publishers' are already ranked by trending.
export const MIN_UNSLOTH_CHECKPOINT_LIKES = 10;

// The same repo has 14-93x fewer likes on ModelScope (Qwen3.8-27B-GGUF 447 vs 6190, Ornith-1.5 6 vs 120),
// so Recommended's like thresholds weigh them up to admit what they admit on Hugging Face.
const MODELSCOPE_LIKES_WEIGHT = 8;

export function recommendedLikes(likes: number | undefined): number {
  return (likes ?? 0) * (getHubSource() === "modelscope" ? MODELSCOPE_LIKES_WEIGHT : 1);
}

export function hasRecommendedCheckpointLikes(result: {
  id: string;
  isGguf: boolean;
  likes?: number;
  tags?: readonly string[];
}): boolean {
  // A safetensors repo that also ships a stray .gguf is still tagged "gguf"; its weights are safetensors.
  const isGgufRepo =
    isGgufLike(result.id) ||
    (result.isGguf &&
      !result.tags?.some((tag) => tag.toLowerCase() === "safetensors"));
  return (
    isGgufRepo ||
    !result.id.toLowerCase().startsWith("unsloth/") ||
    recommendedLikes(result.likes) >= MIN_UNSLOTH_CHECKPOINT_LIKES
  );
}

// Inference-only quant formats Unsloth cannot fine-tune. Matched on the repo
// name since the search listing often omits the quant config.
const NON_FINETUNABLE_NAME =
  /(?:^|[-_/.])(?:fp8|nvfp4|mxfp4|w4a16|w8a8|w8a16|int4|int8|gptq|awq|mobile|litert|tflite)(?:[-_/.]|$)/i;
const FINETUNABLE_QUANT = new Set(["bitsandbytes", "bnb", "bnb_4bit"]);

export function isUnslothFinetunable(result: {
  id: string;
  quantMethod?: string;
}): boolean {
  if (NON_FINETUNABLE_NAME.test(result.id)) return false;
  const quant = result.quantMethod?.toLowerCase();
  return !quant || FINETUNABLE_QUANT.has(quant);
}

/** A shared ?npu= link opens on another filter; true while it still has to switch to NPU. */
export function npuLinkNeedsFormat({
  npu,
  formatFilter,
  modelsMode,
  npuSupported,
}: {
  npu: string | null;
  formatFilter: FormatFilterValue;
  modelsMode: boolean;
  npuSupported: boolean;
}): boolean {
  return npu !== null && formatFilter !== "npu" && modelsMode && npuSupported;
}
