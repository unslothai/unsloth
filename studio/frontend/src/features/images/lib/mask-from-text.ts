// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// No @/ imports, so node:test can load this.

export const MASK_SEGMENT_ROUTES = {
  status: "/api/inference/images/segment/status",
  download: "/api/inference/images/segment/download",
  cancel: "/api/inference/images/segment/cancel",
  release: "/api/inference/images/segment/release",
  segment: "/api/inference/images/segment",
} as const;

export const SEGMENTER_STATUS_EVENT = "unsloth:segmenter-status";

export const MASK_FROM_TEXT_LABEL = "Mask from text";
export const MASK_FROM_TEXT_PLACEHOLDER = "sofa, red lamp, pillow:2";
export const MASK_FROM_TEXT_HINT =
  "Name what to mask, separated by commas. Each name selects its best match; add :N to select up to N, as in pillow:3. The mask lands in the painter, so you can still brush or erase it.";

export interface SegmenterDownload {
  downloading: boolean;
  download_id: string | null;
  error: string | null;
  cancelled: boolean;
  bytes_total: number | null;
  bytes_done: number | null;
}

export interface SegmenterStatus {
  supported: boolean;
  reason: string | null;
  downloaded: boolean;
  loaded: boolean;
  device: string | null;
  variant: string;
  label: string;
  repo: string;
  revision: string;
  gated: boolean;
  license_url: string;
  size_bytes: number | null;
  /** Precision that runs (loaded model's, else this host's pick); size_bytes is its download size until on disk. */
  precision: string | null;
  download: SegmenterDownload;
}

export interface SegmentInstance {
  prompt: string;
  score: number;
  box: [number, number, number, number];
}

export interface SegmentPromptResult {
  text: string;
  max_detections: number;
  found: number;
}

export interface SegmentResult {
  mask: string;
  width: number;
  height: number;
  instances: SegmentInstance[];
  prompts: SegmentPromptResult[];
  device: string;
  elapsed_ms: number;
}

export interface SegmentRequest {
  image: string;
  prompt: string;
  threshold?: number;
}

export interface AppliedMask {
  image: string;
  dataUrl: string;
  additive: boolean;
  /** Replace found nothing: the painter holds a null mask, not a blank PNG. */
  empty?: boolean;
  marks?: boolean;
}

/** Marks go to a painter for marks, a mask to one for masks, and either only onto the picture it was made for. */
export function maskBelongs(mask: AppliedMask, image: string, annotate: boolean): boolean {
  return mask.image === image && annotate === (mask.marks === true);
}

export const DEFAULT_SEGMENTER_LABEL = "SAM 3";

const IDLE_DOWNLOAD: SegmenterDownload = {
  downloading: false,
  download_id: null,
  error: null,
  cancelled: false,
  bytes_total: null,
  bytes_done: null,
};

const num = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null;
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);
const obj = (v: unknown): Record<string, unknown> =>
  v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {};

export function parseSegmenterStatus(raw: unknown): SegmenterStatus {
  const body = obj(raw);
  const d = obj(body.download);
  return {
    supported: body.supported === true,
    reason: str(body.reason),
    downloaded: body.downloaded === true,
    loaded: body.loaded === true,
    device: str(body.device),
    variant: str(body.variant) ?? "",
    label: str(body.label) || DEFAULT_SEGMENTER_LABEL,
    repo: str(body.repo) ?? "",
    revision: str(body.revision) ?? "",
    gated: body.gated === true,
    license_url: str(body.license_url) ?? "",
    size_bytes: num(body.size_bytes),
    precision: str(body.precision),
    download: {
      ...IDLE_DOWNLOAD,
      downloading: d.downloading === true,
      download_id: str(d.download_id),
      error: str(d.error),
      cancelled: d.cancelled === true,
      bytes_total: num(d.bytes_total),
      bytes_done: num(d.bytes_done),
    },
  };
}

function parseBox(v: unknown): [number, number, number, number] | null {
  if (!Array.isArray(v) || v.length !== 4) return null;
  const out = v.map((x) => (typeof x === "number" && Number.isFinite(x) ? x : NaN));
  return out.some(Number.isNaN) ? null : (out as [number, number, number, number]);
}

export function parseSegmentResult(raw: unknown): SegmentResult {
  const body = obj(raw);
  const mask = str(body.mask);
  if (!mask || !mask.startsWith("data:image/")) {
    throw new Error("The segmenter returned no mask.");
  }
  const instances: SegmentInstance[] = [];
  for (const item of Array.isArray(body.instances) ? body.instances : []) {
    const it = obj(item);
    const box = parseBox(it.box);
    const score = typeof it.score === "number" && Number.isFinite(it.score) ? it.score : null;
    if (box === null || score === null) continue;
    instances.push({ prompt: str(it.prompt) ?? "", score, box });
  }
  const prompts: SegmentPromptResult[] = [];
  for (const item of Array.isArray(body.prompts) ? body.prompts : []) {
    const it = obj(item);
    const text = str(it.text);
    if (!text) continue;
    prompts.push({
      text,
      max_detections: Math.max(1, Math.round(num(it.max_detections) ?? 1)),
      found: Math.round(num(it.found) ?? 0),
    });
  }
  return {
    mask,
    width: num(body.width) ?? 0,
    height: num(body.height) ?? 0,
    instances,
    prompts,
    device: str(body.device) ?? "",
    elapsed_ms: num(body.elapsed_ms) ?? 0,
  };
}

export function segmenterPrecisionLabel(precision: string | null | undefined): string | null {
  return precision === "bf16" || precision === "fp8" || precision === "int8"
    ? precision.toUpperCase()
    : null;
}

export function segmenterDownloadNotice(
  status: Pick<SegmenterStatus, "label" | "gated"> & { precision?: string | null },
  size: string | null,
): { text: string; needsLicense: boolean } {
  const label = status.label || DEFAULT_SEGMENTER_LABEL;
  const detail = [segmenterPrecisionLabel(status.precision), size].filter(Boolean).join(", ");
  return {
    text: `Mask from text uses ${label}${detail ? ` (${detail})` : ""}, which is not downloaded yet.`,
    needsLicense: status.gated === true,
  };
}

export function segmenterNeedsDownload(status: SegmenterStatus | null): boolean {
  return status?.supported === true && !status.downloaded;
}

export function segmenterReady(status: SegmenterStatus | null): boolean {
  return status?.supported === true && status.downloaded && !status.download.downloading;
}

export function segmenterDownloadFraction(download: SegmenterDownload): number | null {
  const total = download.bytes_total ?? 0;
  if (!(total > 0)) return null;
  return Math.min(1, Math.max(0, (download.bytes_done ?? 0) / total));
}

/** The backend never keeps more than this many of one concept. */
export const MAX_DETECTIONS = 200;

/** Matches Python's round() (half to even), as the backend does. */
function roundHalfEven(value: number): number {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

export function parseMaskPrompt(text: string): Array<[string, number]> {
  const cleaned = text.replace(/[()]/g, "");
  const out: Array<[string, number]> = [];
  for (const raw of cleaned.split(",")) {
    const part = raw.trim();
    if (!part) continue;
    const m = /^(.+?)\s*:\s*([\d.]+)\s*$/.exec(part);
    if (m) {
      // Number(), not parseFloat: "2.5.1" stays in the concept, as in the backend.
      const value = Number(m[2]);
      if (Number.isFinite(value)) {
        out.push([m[1].trim(), Math.min(MAX_DETECTIONS, Math.max(1, roundHalfEven(value)))]);
        continue;
      }
    }
    out.push([part, 1]);
  }
  return out;
}

export function segmentSummary(result: Pick<SegmentResult, "prompts" | "instances">): string {
  const prompts = result.prompts;
  if (prompts.length === 0) {
    return result.instances.length > 0
      ? `Found ${result.instances.length} object${result.instances.length === 1 ? "" : "s"}.`
      : "Nothing found.";
  }
  const matched = prompts.filter((p) => p.found > 0);
  if (matched.length === 0) return `Nothing found for ${prompts.map((p) => p.text).join(", ")}.`;
  const parts = matched.map((p) => (p.max_detections > 1 ? `${p.text} x${p.found}` : p.text));
  const missing = prompts.filter((p) => p.found === 0).map((p) => p.text);
  const head = `Found ${matched.length} of ${prompts.length}: ${parts.join(", ")}.`;
  return missing.length ? `${head} Not found: ${missing.join(", ")}.` : head;
}

export const MASK_OVERLAY_RGBA: Readonly<Record<"mask" | "paint", readonly [number, number, number, number]>> = {
  mask: [244, 114, 114, 140],
  paint: [255, 255, 255, 255],
};

export function tintMaskPixels(
  layer: Uint8ClampedArray,
  rgba: readonly [number, number, number, number],
): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(layer.length);
  for (let i = 0; i < layer.length; i += 4) {
    const v = Math.max(layer[i], layer[i + 1], layer[i + 2]);
    if (v === 0) continue;
    out[i] = rgba[0];
    out[i + 1] = rgba[1];
    out[i + 2] = rgba[2];
    out[i + 3] = Math.round((rgba[3] * v) / 255);
  }
  return out;
}
