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
  if (formatFilter === "gguf" || formatFilter === "recommended") {
    return normalized === "gguf";
  }
  if (formatFilter === "mlx") return normalized === "mlx";
  if (formatFilter === "npu") return false;
  // "unsloth" is a model source, not a format; the On Device list checks the row's source.
  if (formatFilter === "unsloth") return false;
  return normalized === "safetensors" || normalized === "checkpoint";
}

// Mirrors the backend's looks_like_mlx_repo.
const MLX_NAME_RE = /(?:^|[-_.])mlx(?:$|[-_.])/i;
const MLX_OWNER_PREFIX = "mlx-community/";
const PATH_SEP_RE = /[\\/]/;

export function hasMlxCardTag(model: {
  tags?: readonly string[] | null;
  libraryName?: string | null;
}): boolean {
  return (
    model.libraryName?.toLowerCase() === "mlx" ||
    Boolean(model.tags?.some((tag) => tag.toLowerCase() === "mlx"))
  );
}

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

// Strictest first: mixed NVFP4-FP8 needs Blackwell.
const CHECKPOINT_QUANT_NAME: ReadonlyArray<readonly [string, RegExp]> = [
  ["nvfp4", /(?:^|[-_/.])nvfp4(?:[-_/.]|$)/i],
  ["fp8", /(?:^|[-_/.])fp8(?:[-_/.]|$)/i],
  ["exl3", /(?:^|[-_/.])exl3(?:[-_/.]|$)/i],
];
// A second quant token means the repo is not FP8.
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

export function fp8MayRunDequantized(
  result: { id: string; isGguf: boolean; quantMethod?: string },
  checkpointQuantDequantOnly: readonly string[] | undefined,
): boolean {
  return (
    (checkpointQuantDequantOnly ?? []).includes("fp8_rowwise") &&
    checkpointQuantFormat(result) === "fp8"
  );
}

export function matchesRecommended(
  result: { id: string; isGguf: boolean; quantMethod?: string },
  checkpointQuantFormats: readonly string[],
): boolean {
  if (result.isGguf) return true;
  const format = checkpointQuantFormat(result);
  return format !== null && checkpointQuantFormats.includes(format);
}

/** MLX weights named for a quant (e.g. NVFP4) run only on an MLX host, never as that checkpoint quant. */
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

export function matchesRecommendedDiffusion(
  result: { id: string; isGguf: boolean; quantMethod?: string },
  checkpointQuantFormats: readonly string[],
): boolean {
  return (
    matchesRecommended(result, checkpointQuantFormats) ||
    checkpointQuantFormat(result) === null
  );
}

export const MIN_UNSLOTH_CHECKPOINT_LIKES = 10;

/** A fresh upload has no likes yet, so under a date sort the likes floor would hide it. */
export function sortNeedsLikes(sort: string): boolean {
  return sort !== "createdAt" && sort !== "lastModified";
}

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
  // A safetensors repo with a stray .gguf is still tagged "gguf".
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

// Inference-only quants; names matter because search often omits quant config.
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
