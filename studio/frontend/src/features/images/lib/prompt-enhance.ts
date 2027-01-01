// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// No @/ imports, so node:test can load this file.

export const PROMPT_UPSAMPLER_ROUTES = {
  status: "/api/inference/images/prompt-upsampler/status",
  download: "/api/inference/images/prompt-upsampler/download",
  cancel: "/api/inference/images/prompt-upsampler/cancel",
  preview: "/api/inference/images/prompt-upsampler/preview",
  warm: "/api/inference/images/prompt-upsampler/warm",
  release: "/api/inference/images/prompt-upsampler/release",
} as const;

export const ENHANCE_PROMPT_LABEL = "Enhance prompt";
export const ENHANCE_PROMPT_HINT =
  "Rewrites your prompt into a detailed caption with FLUX.3's prompt upsampler before generating. Fixes most broken poses and hands. Turn off to use your prompt exactly as typed.";

export const H3_IMAGE_FAMILY = "minimax-h3-image";
export const H3_IMAGE_ENHANCE_PROMPT_HINT =
  "Rewrites your prompt into a detailed caption with Qwen3.5-9B before generating, as MiniMax-H3-Image's reference workflow does (on by default there). Edits show it the reference pictures. Turn off to use your prompt exactly as typed.";

export function enhancePromptHint(family: string | null | undefined): string {
  return family === H3_IMAGE_FAMILY ? H3_IMAGE_ENHANCE_PROMPT_HINT : ENHANCE_PROMPT_HINT;
}

export function upsamplerRouteFor(route: string, family: string | null | undefined): string {
  return family ? `${route}?family=${encodeURIComponent(family)}` : route;
}

export type PromptEnhancement = "applied" | "off" | "unavailable" | "failed" | "token_limit";

export interface PromptUpsamplerDownload {
  downloading: boolean;
  model: string | null;
  download_id?: string | null;
  completed_download_ids?: string[];
  variant?: string | null;
  error: string | null;
  cancelled?: boolean;
  cancelled_model?: string | null;
  bytes_total: number | null;
  bytes_done: number | null;
}

export interface PromptUpsamplerStatus {
  supported: boolean;
  downloaded: boolean;
  loaded: boolean;
  repo: string;
  filename: string;
  size_bytes: number;
  mmproj_size_bytes: number;
  mmproj_downloaded: boolean;
  // False while an earlier quant serves; if absent, read as downloaded && mmproj.
  current_downloaded: boolean;
  current_missing_bytes: number;
  current_filename: string;
  override: boolean;
  memory: PromptUpsamplerMemory | null;
  download: PromptUpsamplerDownload;
}

export interface PromptUpsamplerMemory {
  fits: boolean;
  needs_free_bytes: number;
  /** Only there when a prompt with one picture would run as typed. */
  edit_needs_free_bytes?: number;
  free_bytes: number;
}

export interface PromptUpsamplerPreviewRequest {
  prompt: string;
  reference_images?: string[];
  variant?: "distilled" | "base";
  family?: string;
}

const IDLE_DOWNLOAD: PromptUpsamplerDownload = {
  downloading: false,
  model: null,
  error: null,
  bytes_total: null,
  bytes_done: null,
};

const num = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null;
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);

function parseMemory(raw: unknown): PromptUpsamplerMemory | null {
  const m = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  const needs = num(m.needs_free_bytes);
  const free = num(m.free_bytes);
  if (typeof m.fits !== "boolean" || needs === null || free === null) return null;
  const edit = num(m.edit_needs_free_bytes);
  return {
    fits: m.fits,
    needs_free_bytes: needs,
    free_bytes: free,
    ...(edit !== null && edit > free ? { edit_needs_free_bytes: edit } : {}),
  };
}

export function parsePromptUpsamplerStatus(raw: unknown): PromptUpsamplerStatus {
  const body = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  const d =
    body.download && typeof body.download === "object"
      ? (body.download as Record<string, unknown>)
      : {};
  const download: PromptUpsamplerDownload = {
    ...IDLE_DOWNLOAD,
    downloading: d.downloading === true,
    model: str(d.model),
    error: str(d.error),
    bytes_total: num(d.bytes_total),
    bytes_done: num(d.bytes_done),
  };
  if (typeof d.download_id === "string") download.download_id = d.download_id;
  if (typeof d.cancelled === "boolean") download.cancelled = d.cancelled;
  return {
    supported: body.supported === true,
    downloaded: body.downloaded === true,
    loaded: body.loaded === true,
    repo: str(body.repo) ?? "",
    filename: str(body.filename) ?? "",
    size_bytes: num(body.size_bytes) ?? 0,
    mmproj_size_bytes: num(body.mmproj_size_bytes) ?? 0,
    mmproj_downloaded: body.mmproj_downloaded === true,
    current_downloaded:
      typeof body.current_downloaded === "boolean"
        ? body.current_downloaded
        : body.downloaded === true && body.mmproj_downloaded === true,
    current_missing_bytes: num(body.current_missing_bytes) ?? 0,
    current_filename: str(body.current_filename) ?? "",
    override: body.override === true,
    memory: parseMemory(body.memory),
    download,
  };
}

const gb = (bytes: number): string => `${(bytes / 1e9).toFixed(1)} GB`;

export function upsamplerMemoryNote(
  status: Pick<PromptUpsamplerStatus, "memory">,
  withImage = false,
): string | null {
  const memory = status.memory;
  if (!memory) return null;
  if (withImage && memory.edit_needs_free_bytes) {
    return `With one picture the prompt upsampler needs about ${gb(memory.edit_needs_free_bytes)} of free GPU memory and ${gb(memory.free_bytes)} is free now, so edits run with the prompt as typed.`;
  }
  if (memory.fits) return null;
  return `The prompt upsampler needs about ${gb(memory.needs_free_bytes)} of free GPU memory and ${gb(memory.free_bytes)} is free now, so prompts run as typed.`;
}

export function upsamplerNeedsDownload(status: PromptUpsamplerStatus): boolean {
  return (
    status.supported &&
    !status.override &&
    (!status.downloaded || !status.mmproj_downloaded || !status.current_downloaded)
  );
}

export function upsamplerServesEarlierQuant(status: PromptUpsamplerStatus): boolean {
  if (!status.downloaded || status.current_downloaded) return false;
  return (
    status.mmproj_downloaded ||
    (status.current_filename !== "" && status.filename !== "" && status.filename !== status.current_filename)
  );
}

export function upsamplerDownloadBytes(status: PromptUpsamplerStatus): number {
  if (upsamplerServesEarlierQuant(status)) return status.current_missing_bytes;
  return (
    (status.downloaded ? 0 : status.size_bytes) +
    (status.mmproj_downloaded ? 0 : status.mmproj_size_bytes)
  );
}

export function upsamplerDownloadFraction(download: PromptUpsamplerDownload): number | null {
  const total = download.bytes_total ?? 0;
  if (!(total > 0)) return null;
  return Math.min(1, Math.max(0, (download.bytes_done ?? 0) / total));
}

export interface PromptUpsamplerCapability {
  supported: boolean;
  defaultOn: boolean;
}

export function promptUpsamplerCapability(
  status:
    | {
        loaded?: boolean;
        supports_prompt_upsampler?: boolean;
        prompt_upsampler_default?: boolean;
      }
    | null
    | undefined,
  external = false,
): PromptUpsamplerCapability {
  const supported = !external && status?.loaded === true && status.supports_prompt_upsampler === true;
  return { supported, defaultOn: supported && status?.prompt_upsampler_default === true };
}

export function shouldWarmUpsampler(
  enabled: boolean,
  status: Pick<PromptUpsamplerStatus, "supported" | "downloaded" | "download"> | null,
): boolean {
  return enabled && status !== null && status.supported && status.downloaded && !status.download.downloading;
}

/** Only transient warm outcomes retry, not memory or setup ones. */
export const WARM_RETRY_OUTCOMES: ReadonlySet<string> = new Set([
  "generating",
  "loading",
  "gpu",
  "busy",
  "stopped",
  "cancelled",
]);
export const WARM_RETRY_DELAY_MS = 15_000;
export const WARM_RETRY_LIMIT = 8;

export function resolveEnhancePrompt(args: {
  capability: PromptUpsamplerCapability;
  stored: boolean | undefined;
  override?: boolean | null;
}): boolean {
  if (!args.capability.supported) return false;
  if (typeof args.override === "boolean") return args.override;
  if (typeof args.stored === "boolean") return args.stored;
  return args.capability.defaultOn;
}

export function enhancePromptRequestField(
  capability: PromptUpsamplerCapability,
  on: boolean,
): { enhance_prompt?: boolean } {
  return capability.supported ? { enhance_prompt: on } : {};
}

export function upsamplerVariantFor(family: string | null | undefined): "distilled" | "base" {
  return (family ?? "").toLowerCase().includes("base") ? "base" : "distilled";
}

const KEY = "unsloth:images:enhance-prompt-by-family";

export function readEnhanceChoices(): Record<string, boolean> {
  try {
    const value = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    if (!value || typeof value !== "object" || Array.isArray(value)) return {};
    const out: Record<string, boolean> = {};
    for (const [k, v] of Object.entries(value)) if (typeof v === "boolean") out[k] = v;
    return out;
  } catch {
    return {};
  }
}

/** Default choices are dropped so new defaults reach untouched users. */
export function withEnhanceChoice(
  choices: Record<string, boolean>,
  familyKey: string,
  on: boolean,
  defaultOn: boolean,
): Record<string, boolean> {
  if (!familyKey) return choices;
  const next = { ...choices };
  if (on === defaultOn) delete next[familyKey];
  else next[familyKey] = on;
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // private browsing can block storage
  }
  return next;
}

export function enhanceRestoreFor(
  image: { prompt: string; enhanced_prompt?: string | null; prompt_enhancement?: string | null; sources?: { viewer_marked?: boolean } | null },
  exact = false,
): { prompt: string; enhance: boolean | null } {
  const applied = image.prompt_enhancement === "applied";
  const caption = (image.enhanced_prompt ?? "").trim();
  if (image.sources?.viewer_marked && caption) return { prompt: caption, enhance: false };
  if (exact && applied && caption) return { prompt: caption, enhance: false };
  if (applied) return { prompt: image.prompt, enhance: true };
  // unavailable and failed ran as typed despite the user asking: keep enhancing.
  if (image.prompt_enhancement === "off") return { prompt: image.prompt, enhance: false };
  if (["unavailable", "failed", "token_limit"].includes(image.prompt_enhancement ?? "")) {
    return { prompt: image.prompt, enhance: true };
  }
  return { prompt: image.prompt, enhance: null };
}

export function hasEnhancedPrompt(image: {
  prompt: string;
  enhanced_prompt?: string | null;
  prompt_enhancement?: string | null;
}): boolean {
  const caption = (image.enhanced_prompt ?? "").trim();
  return Boolean(caption) && caption !== image.prompt.trim();
}

/** Hash the whole data URL, since the ends often match. */
export function referenceDigest(src: string): string {
  let fnv = 0x811c9dc5;
  let djb = 5381;
  for (let i = 0; i < src.length; i++) {
    const code = src.charCodeAt(i);
    fnv = Math.imul(fnv ^ code, 0x01000193);
    djb = (Math.imul(djb, 33) + code) | 0;
  }
  return `${src.length}:${(fnv >>> 0).toString(16)}:${(djb >>> 0).toString(16)}`;
}

let referenceDigests = new Map<string, string>();

export function clearPreviewDigests(): void {
  referenceDigests = new Map();
}

export function previewSignature(body: PromptUpsamplerPreviewRequest): string {
  const next = new Map<string, string>();
  const refs = (body.reference_images ?? []).map((src) => {
    const digest = next.get(src) ?? referenceDigests.get(src) ?? referenceDigest(src);
    next.set(src, digest);
    return digest;
  });
  referenceDigests = next;
  return JSON.stringify([body.prompt.trim(), body.variant ?? null, refs]);
}

/** ``status`` tells why the upsampler was not available; one that is not downloaded has its own notice. */
export function enhancementNotice(
  outcome: string | null | undefined,
  status?: Pick<PromptUpsamplerStatus, "supported" | "downloaded" | "memory"> | null,
  withImage = false,
): { title: string; description: string } | null {
  if (outcome === "unavailable" && status?.supported && status.downloaded && status.memory) {
    return {
      title: "Prompt used as typed",
      description:
        upsamplerMemoryNote(status, withImage) ??
        "The prompt upsampler could not start beside this model, so the prompt ran unchanged.",
    };
  }
  if (outcome === "failed") {
    return {
      title: "Prompt used as typed",
      description: "The prompt upsampler could not rewrite this prompt, so it ran unchanged.",
    };
  }
  if (outcome === "token_limit") {
    return {
      title: "Prompt used as typed",
      description: "Your token limit is reached, so the prompt was not rewritten.",
    };
  }
  return null;
}

export const ENHANCE_UNSUPPORTED_FAMILY = "\u0000unsupported";

/** An unbound override binds to the first supported family; one set under another family is dropped. */
export function overrideAfterFamilyChange(
  prev: { family: string; on: boolean } | null,
  familyKey: string,
): { family: string; on: boolean } | null {
  if (!prev || !familyKey || prev.family === familyKey) return prev;
  if (prev.family === "") return familyKey === ENHANCE_UNSUPPORTED_FAMILY ? prev : { ...prev, family: familyKey };
  return null;
}

