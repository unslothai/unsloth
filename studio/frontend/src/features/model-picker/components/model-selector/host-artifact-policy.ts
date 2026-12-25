// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { normalizeDenseQuantSchemes } from "../../../../lib/dense-quant-schemes.ts";
import type { SlowMediaRows } from "../../../../lib/slow-media-rows.ts";

/** Backend reports dense quant; its name alone cannot distinguish unsupported accelerators. */
/** "cpu-only": a "gguf-only" host with backend cpu; families with a GGUF row offer only GGUF rows. */
export type HostClass = "unknown" | "gguf-only" | "cpu-only" | "accelerated" | "dense-quant";

const ACCELERATED_BACKENDS = new Set(["cuda", "rocm", "xpu"]);

const GGUF_ONLY_BACKENDS = new Set(["mlx", "cpu"]);

export function classifyHost({
  deviceType,
  deviceBackend,
  budgetKnown,
  denseQuantSupported,
  appleSilicon,
}: {
  deviceType?: string | null;
  deviceBackend?: string | null;
  budgetKnown?: boolean;
  denseQuantSupported?: boolean;
  appleSilicon?: boolean;
}): HostClass {
  const backend = (deviceBackend ?? "").trim().toLowerCase();
  // Backend outranks the OS: deviceType can be the browser's platform (config/env.ts).
  if (backend && budgetKnown && ACCELERATED_BACKENDS.has(backend)) {
    return denseQuantSupported ? "dense-quant" : "accelerated";
  }
  // Outranks the Mac fallback: an Intel Mac has no MPS. Apple Silicon reports cpu while its MLX stack is
  // unusable, yet diffusers still runs dense rows on MPS there, so it keeps "gguf-only".
  if (backend === "cpu" && budgetKnown && !appleSilicon) return "cpu-only";
  // Modular Diffusers needs mem_get_info, which torch.mps lacks.
  if (deviceType === "mac") return "gguf-only";
  if (!(backend && budgetKnown)) return "unknown";
  if (GGUF_ONLY_BACKENDS.has(backend)) return "gguf-only";
  // An unrecognised backend is a new accelerator, not a CPU.
  return "unknown";
}

export function hostIsGgufOnly(host: HostClass): boolean {
  return host === "gguf-only" || host === "cpu-only";
}

export function hostIsAccelerated(host: HostClass): boolean {
  return host === "accelerated" || host === "dense-quant";
}

export function hostRunsDenseQuant(host: HostClass): boolean {
  return host === "dense-quant";
}

/** The two H3 rows differ by roughly 10x in throughput. */
const H3_PIPELINE_ID = "minimaxai/minimax-h3";

/** Refused without an accelerator, keyed by id: MiniMax-H3's Modular workflow is unplaceable
  *  (enable_auto_cpu_offload needs mem_get_info), and the MiniMax-H3-Image pipeline streams through
  *  CUDA / ROCm; its GGUF row runs there instead. */
const UNPLACEABLE_WITHOUT_ACCELERATOR = new Set([H3_PIPELINE_ID, "minimaxai/minimax-h3-image"]);

/** Structural, so this module imports no catalog types. */
export interface OfferableGroup {
  scope: string;
  artifacts: ReadonlyArray<{ repoId: string; format: string }>;
  nativeGgufRoute?: boolean;
}

/** Only browse rows are filtered; a model already on disk keeps its row. On a CPU-only host a family with a GGUF row
 *  (or ``nativeGgufRoute``) offers only GGUF rows; the backend refuses dense loads there. */
export function curatedArtifactIsOfferable(
  repoId: string,
  host: HostClass,
  group?: OfferableGroup | null,
): boolean {
  if (!hostIsGgufOnly(host)) return true;
  if (UNPLACEABLE_WITHOUT_ACCELERATOR.has(repoId.trim().toLowerCase())) return false;
  if (host !== "cpu-only" || !group || (group.scope !== "image" && group.scope !== "video")) return true;
  const id = repoId.trim().toLowerCase();
  const artifact = group.artifacts.find((a) => a.repoId.trim().toLowerCase() === id);
  if (!artifact || artifact.format === "gguf") return true;
  return !(group.nativeGgufRoute || group.artifacts.some((a) => a.format === "gguf"));
}

const H3_GGUF_ID = "unsloth/minimax-h3-gguf";

/** Dense 8-bit schemes that share the one user-facing label; see ``densePerfSuffix``. */
const DENSE_EIGHT_BIT = new Set(["int8", "fp8", "mxfp8"]);

export function densePerfSuffix(
  denseQuantSchemes?: readonly string[] | null,
): string {
  const scheme = normalizeDenseQuantSchemes(denseQuantSchemes)[0];
  if (!scheme) return "Fast";
  // Names the fast tier, not the scheme: 8-bit schemes all render as FP8 so reordering does not rename.
  return DENSE_EIGHT_BIT.has(scheme) ? "Fast FP8" : `Fast ${scheme.toUpperCase()}`;
}

/** "Slow" for a GGUF or bitsandbytes row, null off an accelerator. The backend's measured answer for this card wins;
 *  without one a GGUF is the slow row beside a dense one, and a model's only row is never slow. */
export function slowRowSuffix(
  artifact: { repoId: string; format: string },
  host: HostClass,
  hasOtherRows: boolean,
  slowRows?: SlowMediaRows | null,
): string | null {
  if (!hostIsAccelerated(host) || !hasOtherRows) return null;
  const slow = slowRows?.[artifact.repoId.trim().toLowerCase()] ?? artifact.format === "gguf";
  return slow ? "Slow" : null;
}

/** An "unknown" host keeps the full list so an older backend does not lose controls. */
export function hostOffersDensePrecision(host: HostClass): boolean {
  return !hostIsGgufOnly(host);
}

export function h3PerfSuffix(
  repoId: string,
  host: HostClass,
  denseQuantSchemes?: readonly string[] | null,
): string | null {
  if (!hostIsAccelerated(host)) return null;
  const id = repoId.trim().toLowerCase();
  if (id === H3_PIPELINE_ID) return densePerfSuffix(denseQuantSchemes);
  if (id === H3_GGUF_ID) return "Slow";
  return null;
}

/** Only these video pipelines run a quantized DiT on fp8/int8; dense-quant rule is image-only. */
const DENSE_QUANT_VIDEO_PIPELINES = new Set(["lightricks/ltx-2.5-diffusers"]);

/** Speed qualifier for those video rows, from the same host scheme list as the image rows. */
export function videoDensePerfSuffix(
  repoId: string,
  host: HostClass,
  denseQuantSchemes?: readonly string[] | null,
): string | null {
  if (!hostRunsDenseQuant(host)) return null;
  return DENSE_QUANT_VIDEO_PIPELINES.has(repoId.trim().toLowerCase())
    ? densePerfSuffix(denseQuantSchemes)
    : null;
}
