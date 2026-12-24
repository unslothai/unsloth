// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth/api";
import { type TranslationKey, translate } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import {
  compactSearchHaystack,
  compactSearchTerms,
  compactHaystackHasTerms,
} from "@/lib/search-match";
import { readSseJsonEvents } from "@/lib/sse-json-events";
import type { NpuCompat } from "./compat";
import { npuSearchText } from "./display-name";

export const NPU_MODEL_PREFIX = "lemonade:";

export function isNpuModelId(
  value: string | null | undefined,
): value is string {
  return typeof value === "string" && value.startsWith(NPU_MODEL_PREFIX);
}

export interface NpuValidation {
  ready: boolean;
  problems: string[];
}

export interface NpuStatus {
  supported: boolean;
  hardware: {
    present: boolean;
    supported: boolean;
    family?: string;
    name?: string;
    driver?: string | null;
    driver_version?: string | null;
    firmware_version?: string | null;
  };
  runtime_installed: boolean;
  runtime_running: boolean;
  state: string;
  ready: boolean;
  error: string | null;
  validation: NpuValidation | null;
  help_url: string | null;
  loaded_model: string | null;
  context_length: number | null;
  loading_model: string | null;
  /** Installed runtime versions; absent from servers that predate them. */
  versions?: { lemonade: string | null; fastflowlm: string | null };
  /** This PC's GPU outruns its NPU (Strix Halo); null until the GPU scan answers, absent from servers that predate it. */
  gpu_recommended?: boolean | null;
  /** About how much memory this PC can give the NPU, in GB; null when unknown. */
  memory_window_gb?: number | null;
}

export interface NpuModel {
  id: string;
  model_path: string;
  checkpoint: string;
  size_gb: number | null;
  downloaded: boolean;
  labels: string[];
  supports_vision: boolean;
  supports_reasoning: boolean;
  supports_tools: boolean;
  max_context_length: number | null;
  resume_percent: number | null;
  /** FastFlowLM's Hugging Face repo (owner/name) and revision; absent from older servers. */
  hf_repo?: string | null;
  hf_revision?: string | null;
  /** Size plus load overhead, in GB. */
  memory_needed_gb?: number | null;
  /** false when the model is larger than the NPU memory window; null when unknown. */
  fits_memory?: boolean | null;
  /** A Q4NX folder converted on the Export page; absent from servers that predate them. */
  local?: NpuLocalModel | null;
  /** The Lemonade recipe serving it: "flm" (FastFlowLM) or "ryzenai-llm" (ONNX Runtime GenAI). */
  recipe?: string | null;
  /** "hybrid" for an ONNX model that prefills on the NPU and decodes on the iGPU. */
  execution?: "npu" | "hybrid" | null;
}

export const NPU_ONNX_RECIPE = "ryzenai-llm";

/** Whether AMD's ONNX Runtime GenAI serves it, so FastFlowLM's settings do not apply. */
export function isNpuOnnxModel(model: Pick<NpuModel, "recipe">): boolean {
  return model.recipe === NPU_ONNX_RECIPE;
}

/** Where the model runs, as rows show it: "NPU", or "NPU + iGPU" for an ONNX hybrid model. */
export function npuEngineLabel(
  model: Pick<NpuModel, "recipe" | "execution">,
): string {
  if (!isNpuOnnxModel(model)) return "NPU";
  return model.execution === "hybrid" ? "NPU + iGPU (ONNX)" : "NPU (ONNX)";
}

export interface NpuLocalModel {
  folder: string;
  /** FastFlowLM catalog tag whose NPU kernels run it. */
  base: string | null;
  problem: string | null;
}

export function npuRowsFor(
  models: NpuModel[] | null,
  {
    onDevice,
    query,
  }: {
    onDevice: boolean;
    query: string;
  },
): NpuModel[] {
  const terms = compactSearchTerms(query);
  return (models ?? [])
    .filter(
      (model) =>
        (!onDevice || model.downloaded) &&
        (terms.length === 0 ||
          compactHaystackHasTerms(
            compactSearchHaystack(npuSearchText(model), model.local?.folder),
            terms,
          )),
    )
    .sort((a, b) => npuRank(a.checkpoint) - npuRank(b.checkpoint));
}

// The popular NPU models, pinned first in every NPU list; the backend's order follows.
const NPU_POPULAR = [
  "qwen3.6-moe:35b-a3b",
  "qwen3.8-mtp:27b",
  "gemma4-it:12b",
  "qwen3.5:9b",
  "qwen3vl-it:4b",
  "lfm3:1.7b",
];

function npuRank(checkpoint: string): number {
  const rank = NPU_POPULAR.indexOf(checkpoint);
  return rank === -1 ? NPU_POPULAR.length : rank;
}

export interface NpuCapability {
  key: "vision" | "reasoning" | "tools";
  label: string;
}

export function npuCapabilities(model: NpuModel): NpuCapability[] {
  const out: NpuCapability[] = [];
  if (model.supports_vision) out.push({ key: "vision", label: "Vision" });
  if (model.supports_reasoning)
    out.push({ key: "reasoning", label: "Reasoning" });
  if (model.supports_tools) out.push({ key: "tools", label: "Tools" });
  return out;
}

export function npuContextLabel(tokens: number | null): string | null {
  if (tokens == null || tokens <= 0) return null;
  return tokens >= 1024 && tokens % 1024 === 0
    ? `${tokens / 1024}K context`
    : `${tokens.toLocaleString("en-US")} context`;
}

/** The note for a PC whose GPU is the faster place for these models; the NPU stays usable. */
export function npuGpuHint(status: NpuStatus | null): string | null {
  return status?.gpu_recommended
    ? translate("composerModelPicker.npu.setup.gpuFaster")
    : null;
}

/** A status read before the backend's GPU scan finished: worth one more read for the hint. */
export function npuStatusIsProvisional(status: NpuStatus | null): boolean {
  return status?.gpu_recommended === null;
}

// One inventory pass can sit through nvidia-smi's 10 s timeout and then a 10 s AMD probe, so the
// re-read window has to outlast both; bounded so a host that never answers is not polled forever.
const NPU_PROVISIONAL_RETRY_MS = 2000;
const NPU_PROVISIONAL_RETRIES = 20;

/** How long to wait before re-reading a provisional status, or null to stop (settled, or out of tries). */
export function npuProvisionalRetryMs(
  status: NpuStatus | null,
  attempt: number,
): number | null {
  return npuStatusIsProvisional(status) && attempt < NPU_PROVISIONAL_RETRIES
    ? NPU_PROVISIONAL_RETRY_MS
    : null;
}

export function npuSizeLabel(sizeGb: number | null): string | null {
  if (sizeGb == null) return null;
  return sizeGb < 1
    ? `${Math.round(sizeGb * 1000)} MB`
    : `${sizeGb.toFixed(1)} GB`;
}

/** Row tag for a model the backend says is larger than the NPU memory window. */
export function npuMemoryTag(model: NpuModel): string | null {
  return model.fits_memory === false ? "May not fit NPU memory" : null;
}

/** The full warning for such a model, or null. It only warns: the window is an estimate. */
export function npuMemoryWarning(
  model: NpuModel,
  status: Pick<NpuStatus, "memory_window_gb">,
): string | null {
  if (model.fits_memory !== false) return null;
  const needed = model.memory_needed_gb;
  const window = status.memory_window_gb;
  if (needed == null || window == null) {
    return "This model may need more NPU memory than this PC can give the NPU.";
  }
  return `Needs about ${Math.round(needed)} GB of NPU memory; this PC can give the NPU about ${Math.round(window)} GB.`;
}

/** FastFlowLM pins repos by branch, which moves; only a commit revision matches the hash-checked files. */
export function npuReadmeNote(model: NpuModel): string | null {
  return model.hf_repo && !/^[0-9a-f]{40}$/i.test(model.hf_revision ?? "")
    ? "Latest on Hugging Face (may be newer than the installed files)"
    : null;
}

export function npuResumeLabel(model: NpuModel): string | null {
  return model.resume_percent == null
    ? null
    : `${model.resume_percent}% downloaded`;
}

export function npuRowDetails(model: NpuModel): string[] {
  return [
    npuEngineLabel(model),
    model.local ? "Converted" : null,
    npuSizeLabel(model.size_gb),
    npuMemoryTag(model),
    npuResumeLabel(model),
  ].filter((part): part is string => Boolean(part));
}

export function npuRowTooltip(model: NpuModel): string | null {
  if (!model.local) return null;
  const { folder, problem } = model.local;
  // A folder saved outside the exports root comes as its full path.
  const where = /^(\/|[A-Za-z]:\/)/.test(folder) ? folder : `exports/${folder}`;
  return problem
    ? translate("composerModelPicker.npu.cantLoad", { folder, problem })
    : translate("composerModelPicker.npu.convertedFrom", { where });
}

export function npuDeleteDescription(model: NpuModel): string {
  return translate(
    model.local ? "composerModelPicker.npu.deleteConverted" : "composerModelPicker.npu.deleteFiles",
  );
}

/** Rehashing kept files before a resume, or Lemonade registering the files after the download. */
export type NpuDownloadPhase = "verifying" | "finishing";

const NPU_PROGRESS = {
  reconnecting: {
    plain: "composerModelPicker.npu.progress.reconnecting",
    percent: "composerModelPicker.npu.progress.reconnectingPercent",
  },
  verifying: {
    plain: "composerModelPicker.npu.progress.verifying",
    percent: "composerModelPicker.npu.progress.verifyingPercent",
  },
  downloading: {
    plain: "composerModelPicker.npu.progress.downloading",
    percent: "composerModelPicker.npu.progress.downloadingPercent",
  },
} as const satisfies Record<
  string,
  { plain: TranslationKey; percent: TranslationKey }
>;

export function npuDownloadLabel(
  percent: number | null | undefined,
  reconnecting = false,
  phase?: NpuDownloadPhase,
): string {
  if (phase === "finishing" && !reconnecting) {
    return translate("composerModelPicker.npu.progress.finishing");
  }
  const state = reconnecting
    ? "reconnecting"
    : phase === "verifying"
      ? "verifying"
      : "downloading";
  return percent == null
    ? translate(NPU_PROGRESS[state].plain)
    : translate(NPU_PROGRESS[state].percent, { percent: Math.round(percent) });
}

export interface NpuDownloadEvent {
  event: string;
  percent?: number;
  bytes_downloaded?: number;
  bytes_total?: number;
  file?: string;
  file_index?: number;
  total_files?: number;
  error?: string;
}

export async function getNpuStatus(signal?: AbortSignal): Promise<NpuStatus> {
  const response = await authFetch("/api/npu/status", { signal });
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not read the NPU status"),
    );
  }
  return (await response.json()) as NpuStatus;
}

export async function getNpuCompat(): Promise<NpuCompat> {
  const response = await authFetch("/api/npu/compat");
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not read NPU model support"),
    );
  }
  return (await response.json()) as NpuCompat;
}

export async function enableNpu(): Promise<NpuStatus> {
  const response = await authFetch("/api/npu/enable", { method: "POST" });
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not enable the NPU runtime"),
    );
  }
  return (await response.json()) as NpuStatus;
}

export async function listNpuModels(): Promise<NpuModel[]> {
  const response = await authFetch("/api/npu/models");
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not list NPU models"),
    );
  }
  return ((await response.json()) as { models: NpuModel[] }).models;
}

export interface NpuRunningDownload {
  model: string;
  percent: number | null;
}

export async function listNpuDownloads(): Promise<NpuRunningDownload[]> {
  const response = await authFetch("/api/npu/downloads");
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not list NPU downloads"),
    );
  }
  return ((await response.json()) as { downloads: NpuRunningDownload[] })
    .downloads;
}

export async function deleteNpuModel(id: string): Promise<void> {
  const response = await authFetch(
    `/api/npu/models/${encodeURIComponent(id)}`,
    {
      method: "DELETE",
    },
  );
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not delete the model"),
    );
  }
}

export async function cancelNpuModelDownload(id: string): Promise<void> {
  const response = await authFetch(
    `/api/npu/models/${encodeURIComponent(id)}/download/cancel`,
    { method: "POST" },
  );
  // 404: the pull already ended.
  if (!response.ok && response.status !== 404) {
    throw new Error(
      await readFastApiError(response, "Could not cancel the download"),
    );
  }
}

export async function deleteNpuModelByCheckpoint(
  checkpoint: string,
): Promise<string> {
  const response = await authFetch(
    `/api/npu/checkpoints/${encodeURIComponent(checkpoint)}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not delete the model"),
    );
  }
  return ((await response.json()) as { model: string }).model;
}

export async function downloadNpuModel(
  id: string,
  onProgress: (event: NpuDownloadEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await authFetch(
    `/api/npu/models/${encodeURIComponent(id)}/download`,
    { method: "POST", signal },
  );
  if (!response.ok || !response.body) {
    throw new Error(
      await readFastApiError(response, "Could not download the model"),
    );
  }
  await readDownloadStream(response.body, onProgress);
}

export async function followNpuModelDownload(
  id: string,
  onProgress: (event: NpuDownloadEvent) => void,
): Promise<void> {
  const response = await authFetch(
    `/api/npu/models/${encodeURIComponent(id)}/download`,
  );
  if (response.status === 404) return;
  if (!response.ok || !response.body) {
    throw new Error(
      await readFastApiError(response, "Could not follow the download"),
    );
  }
  await readDownloadStream(response.body, onProgress);
}

export class NpuDownloadError extends Error {}

export class NpuDownloadCancelled extends NpuDownloadError {}

async function readDownloadStream(
  body: ReadableStream<Uint8Array>,
  onProgress: (event: NpuDownloadEvent) => void,
): Promise<void> {
  for await (const event of readSseJsonEvents<NpuDownloadEvent>(body)) {
    if (event.event === "error") {
      throw new NpuDownloadError(event.error || "The download failed");
    }
    if (event.event === "cancelled") {
      throw new NpuDownloadCancelled("The download was cancelled");
    }
    onProgress(event);
    if (event.event === "complete") return;
  }
  throw new Error("The download ended before it completed");
}
