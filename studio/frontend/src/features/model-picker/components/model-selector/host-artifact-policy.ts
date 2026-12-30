// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { normalizeDenseQuantSchemes } from "../../../../lib/dense-quant-schemes.ts";
import { type MediaOffers, type OfferKind, offersOf } from "../../../../lib/media-offers.ts";
import type { SlowMediaRows } from "../../../../lib/slow-media-rows.ts";

export type HostClass =
  | "unknown"
  | "gguf-only"
  | "cpu-only"
  | "torch-free"
  | "accelerated"
  | "dense-quant";

const ACCELERATED_BACKENDS = new Set(["cuda", "rocm", "xpu"]);

const GGUF_ONLY_BACKENDS = new Set(["mlx", "cpu"]);

export function classifyHost({
  deviceType,
  deviceBackend,
  budgetKnown,
  denseQuantSupported,
  appleSilicon,
  torchInstalled,
}: {
  deviceType?: string | null;
  deviceBackend?: string | null;
  budgetKnown?: boolean;
  denseQuantSupported?: boolean;
  appleSilicon?: boolean;
  torchInstalled?: boolean;
}): HostClass {
  if (torchInstalled === false) return "torch-free";
  const backend = (deviceBackend ?? "").trim().toLowerCase();
  // Backend outranks OS: deviceType may be browser's.
  if (backend && budgetKnown && ACCELERATED_BACKENDS.has(backend)) {
    return denseQuantSupported ? "dense-quant" : "accelerated";
  }
  // Apple Silicon may report cpu yet run dense on MPS.
  if (backend === "cpu" && budgetKnown && !appleSilicon) return "cpu-only";
  if (deviceType === "mac") return "gguf-only";
  if (!(backend && budgetKnown)) return "unknown";
  if (GGUF_ONLY_BACKENDS.has(backend)) return "gguf-only";
  return "unknown";
}

export function hostIsGgufOnly(host: HostClass): boolean {
  return host === "gguf-only" || host === "cpu-only" || host === "torch-free";
}

export function hostIsAccelerated(host: HostClass): boolean {
  return host === "accelerated" || host === "dense-quant";
}

export function hostRunsDenseQuant(host: HostClass): boolean {
  return host === "dense-quant";
}

const H3_PIPELINE_ID = "minimaxai/minimax-h3";

const UNPLACEABLE_WITHOUT_ACCELERATOR = new Set([H3_PIPELINE_ID, "minimaxai/minimax-h3-image"]);

export interface OfferableGroup {
  scope: string;
  canonicalId?: string;
  artifacts: ReadonlyArray<{ repoId: string; format: string; loadKind?: string }>;
  nativeGgufRoute?: boolean;
  torchFreeOnly?: boolean;
}

/** Which of a model's offers a listed repository is; null for a build outside them, like bnb-4bit. */
export function offerKindOf(
  artifact: { format: string; loadKind?: string },
  offers: readonly OfferKind[],
): OfferKind | null {
  if (artifact.format === "gguf") return "gguf";
  if (artifact.format !== "bf16") return null;
  // A single file runs as it is stored.
  return offers.includes("fast_fp8") && artifact.loadKind === "pipeline" ? "fast_fp8" : "full";
}

export function curatedArtifactIsOfferable(
  repoId: string,
  host: HostClass,
  group?: OfferableGroup | null,
  mediaOffers?: MediaOffers | null,
): boolean {
  if (group?.torchFreeOnly && host !== "torch-free") return false;
  const listed = group?.artifacts.find((a) => a.repoId.toLowerCase() === repoId.trim().toLowerCase());
  const model = listed && offersOf(mediaOffers, repoId, listed.format === "gguf" ? null : group?.canonicalId);
  const kind = model && offerKindOf(listed, model.offers);
  // No builds: PyTorch may be missing before the page knows it, so the host decides.
  if (kind && model.offers.length > 0) return model.offers.includes(kind);
  if (!hostIsGgufOnly(host)) return true;
  if (UNPLACEABLE_WITHOUT_ACCELERATOR.has(repoId.trim().toLowerCase())) return false;
  if (host === "gguf-only" || !group || (group.scope !== "image" && group.scope !== "video")) return true;
  const id = repoId.trim().toLowerCase();
  const artifact = group.artifacts.find((a) => a.repoId.trim().toLowerCase() === id);
  if (!artifact || artifact.format === "gguf") return true;
  if (host === "torch-free") return false;
  return !(group.nativeGgufRoute || group.artifacts.some((a) => a.format === "gguf"));
}

/** Runs on this computer once PyTorch is added: a light install lists it and asks when it is picked. */
export function curatedArtifactNeedsPyTorch(
  repoId: string,
  host: HostClass,
  group?: OfferableGroup | null,
): boolean {
  if (host !== "torch-free" || !group || (group.scope !== "image" && group.scope !== "video")) return false;
  const id = repoId.trim().toLowerCase();
  return group.artifacts.some((a) => a.repoId.trim().toLowerCase() === id && a.format !== "gguf");
}

/** The GGUF version of a curated model that this host can run; it may be listed in a group of its own. */
export function curatedGgufFor<G extends OfferableGroup & { displayName: string }>(
  group: G,
  catalog: readonly G[],
  host: HostClass,
  mediaOffers?: MediaOffers | null,
): G["artifacts"][number] | undefined {
  return catalog
    .filter((other) => other.scope === group.scope && other.displayName === group.displayName)
    .flatMap((other) => other.artifacts.filter((a) => a.format === "gguf" && curatedArtifactIsOfferable(a.repoId, host, other, mediaOffers)))
    .at(0);
}

const H3_GGUF_ID = "unsloth/minimax-h3-gguf";

/** The one name of a model that runs in INT8 or FP8. */
export const FAST_FP8 = "Fast FP8";

const DENSE_EIGHT_BIT = new Set(["int8", "fp8", "mxfp8"]);

export function densePerfSuffix(
  denseQuantSchemes?: readonly string[] | null,
): string {
  const scheme = normalizeDenseQuantSchemes(denseQuantSchemes)[0];
  if (!scheme) return "Fast";
  return DENSE_EIGHT_BIT.has(scheme) ? FAST_FP8 : `Fast ${scheme.toUpperCase()}`;
}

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

/** "unknown" keeps all rows for old backends. */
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

const DENSE_QUANT_VIDEO_PIPELINES = new Set(["lightricks/ltx-2.5-diffusers"]);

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
