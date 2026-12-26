// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** No `@/` imports: node tests load this file. */

export {
  classifyMemoryFit,
  worseMemoryFit,
  type MemoryFitVerdict,
} from "../../../lib/memory/verdict.ts";
export { MEMORY_FIT_TIGHT_RATIO } from "../../../lib/memory/thresholds.ts";

import "../../../i18n/en/surfaces.ts";
import {
  classifyMemoryFit,
  worseMemoryFit,
} from "../../../lib/memory/verdict.ts";
import type { MemoryFitVerdict } from "../../../lib/memory/verdict.ts";
import { formatBytesGiB } from "../../../lib/memory/format.ts";
import type {
  ReconciledGpuSelection,
  SystemGpuDevice,
} from "../../../hooks/gpu-selection.ts";
import { gpuMemoryTotalsGb, sharesHostMemory } from "../../../hooks/gpu-vram.ts";
import type { MlxOffload } from "./per-model-config.ts";
import type { TranslationKey } from "../../../i18n/messages.ts";
import type { InterpolationValues } from "../../../i18n/types.ts";

export type MemoryTranslate = (
  key: TranslationKey,
  values?: InterpolationValues,
) => string;

export const formatMemoryGb = formatBytesGiB;

export function memoryFigureCandidates(
  bytes: number,
  bounded: boolean,
): string[] {
  const safe = Number.isFinite(bytes) && bytes > 0 ? bytes : 0;
  const prefix = bounded ? "≥ " : "";
  const candidates: string[] = bounded ? [] : [formatMemoryGb(safe)];
  for (const [index, unit] of ["GiB", "TiB", "PiB", "EiB"].entries()) {
    const amount = safe / 1024 ** (index + 3);
    if (index > 0 && amount < 1) break;
    for (const decimals of [2, 1, 0]) {
      const factor = 10 ** decimals;
      const rounded = bounded ? Math.floor(amount * factor) / factor : amount;
      candidates.push(`${prefix}${rounded.toFixed(decimals)} ${unit}`);
    }
  }
  return [...new Set(candidates)];
}

export interface MemoryAdvisory {
  tone: "warn" | "muted";
  text: string;
}

export interface MemoryFitEstimate {
  perGpu?: readonly { gpuId: number }[];
  gpuBytes: number;
  totalBytes: number;
  kvEstimable: boolean;
  drafterKvUnsized: boolean;
  adaptersUnsized: boolean;
  /** `--n-cpu-moe` is set, so the GPU figure ignores it and reads high. */
  moeOffloadUnmodelled: boolean;
  /** False if the loader will shrink the context to fit; absent means pinned. */
  contextIsPinned?: boolean;
  gpuFloorBytes?: number | null;
  floorCanOffload?: boolean;
  nCtx?: number;
}

export interface MemoryFitCapacity {
  gpuCapacityGb: number;
  totalCapacityGb: number;
  systemRamCapacityGb: number;
  freeGpuCapacityGb: number;
  freeGpuCapacityKnown?: boolean;
  freeGpuReserveDeficitGb?: number;
  usableSystemRamGb: number;
  usableSystemRamKnown?: boolean;
  systemRamReserveDeficitGb?: number;
  singleMemoryPool: boolean;
  reclaimableTotalBytes?: number;
  reclaimableGpuBytes?: number;
}

function reclaimableBytes(value: number | undefined): number {
  return Number.isFinite(value) && (value as number) > 0 ? (value as number) : 0;
}

export function resolveReclaimableMemoryCredit(
	estimate:
		| (Pick<MemoryFitEstimate, "totalBytes" | "gpuBytes"> & {
				weightsBytes: number;
				moeOffloadUnmodelled?: boolean;
		  })
		| null,
	residentPool: ReconciledGpuSelection,
	requestedPool: ReconciledGpuSelection,
	{
		cpuFallback = false,
		devices = [],
		gpuPlacementKnown = false,
		appleUnifiedMemory = false,
	}: {
		cpuFallback?: boolean;
		devices?: SystemGpuDevice[];
		gpuPlacementKnown?: boolean;
		appleUnifiedMemory?: boolean;
	} = {},
): { totalBytes: number; gpuBytes: number } {
	const total = reclaimableBytes(estimate?.totalBytes);
	const gpu = Math.min(reclaimableBytes(estimate?.gpuBytes), total);
	if (
		!estimate ||
		!Number.isFinite(estimate.weightsBytes) ||
		estimate.weightsBytes < 0
	)
		return { totalBytes: 0, gpuBytes: 0 };
	const files = Math.min(estimate.weightsBytes, total);
	const includesResidentPool =
		!requestedPool.ids?.length ||
		(residentPool.ids != null &&
			residentPool.ids.length > 0 &&
			residentPool.indexKind != null &&
			residentPool.indexKind === requestedPool.indexKind &&
			residentPool.ids.every((id) => requestedPool.ids!.includes(id)));
	const residentDevices = residentPool.ids?.length
		? devices.filter(
				(device) =>
					device.indexKind === residentPool.indexKind &&
					residentPool.ids!.includes(device.index),
			)
		: devices;
	const topologyKnown =
		residentDevices.length > 0 &&
		(!residentPool.ids?.length ||
			(residentPool.indexKind != null &&
				residentPool.ids.every((id) =>
					residentDevices.some((device) => device.index === id),
				))) &&
		residentDevices.every(
			(device) =>
				(sharesHostMemory(device) && device.sharedMemoryHostBackedGb == null) ||
				(Number.isFinite(device.memoryTotalGb) && device.memoryTotalGb > 0),
		);
	const independentGb = appleUnifiedMemory
		? 0
		: gpuMemoryTotalsGb(
				residentDevices.map((device) => ({
					memory_total_gb: device.memoryTotalGb,
					shared_memory: sharesHostMemory(device),
					shared_memory_host_backed_gb: device.sharedMemoryHostBackedGb,
				})),
			).dedicated;
	// File-backed pages may already count as available RAM; their pool split is unknown.
	const gpuMayUseHost =
		appleUnifiedMemory ||
		!topologyKnown ||
		residentDevices.some(sharesHostMemory);
	const gpuCredit =
		includesResidentPool &&
		gpuPlacementKnown &&
		!cpuFallback &&
		!estimate.moeOffloadUnmodelled
			? Math.max(0, gpu - (gpuMayUseHost ? files : 0))
			: 0;
	// Only bytes beyond all independent capacity are certainly backed by host RAM.
	const sharedHostCredit =
		gpuCredit === 0 && (appleUnifiedMemory || topologyKnown)
			? Math.max(0, gpu - independentGb * 1024 ** 3 - files)
			: 0;
	return {
		totalBytes: Math.max(0, total - gpu - files) + gpuCredit + sharedHostCredit,
		gpuBytes: gpuCredit,
	};
}

export interface MemoryFitResult {
  cpuOnly: boolean;
  rawGpuFit: MemoryFitVerdict;
  gpuFit: MemoryFitVerdict;
  freeGpuFit: MemoryFitVerdict;
  gpuPressured: boolean;
  hostShareBytes: number;
  usableHostFit: MemoryFitVerdict;
  hostPressured: boolean;
  hostShareFit: MemoryFitVerdict;
  totalFit: MemoryFitVerdict;
  bounded: boolean;
  prefix: string;
  advisory: MemoryAdvisory | null;
}

function hasContextFloor(estimate: MemoryFitEstimate): boolean {
  return estimate.contextIsPinned === false && Number.isFinite(estimate.gpuFloorBytes);
}

/** Auto past capacity uses the GPU floor; host terms stay native as an upper bound (fitted context unknown). */
function autoContextFigures(
  estimate: MemoryFitEstimate,
  capacity: MemoryFitCapacity,
  cpuOnly: boolean,
): { gpuBytes: number; totalBytes: number; contextShrinks: boolean } {
  const native = { gpuBytes: estimate.gpuBytes, totalBytes: estimate.totalBytes, contextShrinks: false };
  if (
    cpuOnly ||
    !hasContextFloor(estimate) ||
    !Number.isFinite(estimate.gpuBytes) ||
    !Number.isFinite(estimate.totalBytes)
  ) {
    return native;
  }
  const nativeFit = capacity.singleMemoryPool
    ? classifyMemoryFit(estimate.totalBytes, capacity.totalCapacityGb)
    : classifyMemoryFit(estimate.gpuBytes, capacity.gpuCapacityGb);
  if (nativeFit !== "exceeds") {
    return native;
  }
  const shrink = Math.max(0, estimate.gpuBytes - (estimate.gpuFloorBytes as number));
  return {
    gpuBytes: estimate.gpuBytes - shrink,
    totalBytes: estimate.totalBytes - shrink,
    contextShrinks: true,
  };
}

/** Free-memory verdicts only warn: the resident model unloads first. */
export function resolveMemoryFit(
  estimate: MemoryFitEstimate,
  capacity: MemoryFitCapacity,
  tr: MemoryTranslate,
): MemoryFitResult {
  const { singleMemoryPool } = capacity;
  // An unplaced override may use a card, so zero GPU bytes prove nothing.
  const cpuOnly =
    !singleMemoryPool &&
    estimate.gpuBytes === 0 &&
    estimate.totalBytes > 0 &&
    !estimate.moeOffloadUnmodelled;
  const { gpuBytes, totalBytes, contextShrinks } = autoContextFigures(
    estimate,
    capacity,
    cpuOnly,
  );
  const rawGpuFit = classifyMemoryFit(gpuBytes, capacity.gpuCapacityGb);
  const reclaimableTotal = reclaimableBytes(capacity.reclaimableTotalBytes);
  // Clamped so the host share is never credited negative.
  const reclaimableGpu = Math.min(
    reclaimableBytes(capacity.reclaimableGpuBytes),
    reclaimableTotal,
  );
  const freeGpuFit = classifyAvailableMemory(
    singleMemoryPool ? totalBytes : gpuBytes,
    capacity.freeGpuCapacityGb,
    capacity.freeGpuCapacityKnown,
    singleMemoryPool ? reclaimableTotal : reclaimableGpu,
    capacity.freeGpuReserveDeficitGb,
  );
  const gpuPressured = freeGpuFit === "exceeds" || freeGpuFit === "tight";
  const gpuMostlyFree =
    !singleMemoryPool &&
    capacity.freeGpuCapacityKnown === true &&
    capacity.gpuCapacityGb > 0 &&
    capacity.freeGpuCapacityGb >= 0.85 * capacity.gpuCapacityGb;
  const floorFitsFree =
    estimate.floorCanOffload === true ||
    (estimate.gpuFloorBytes ?? Infinity) <= capacity.freeGpuCapacityGb * 1024 ** 3;
  const hostShareBytes =
    Number.isFinite(totalBytes) && Number.isFinite(gpuBytes)
      ? Math.max(0, totalBytes - gpuBytes)
      : 0;
  const usableHostFit = classifyAvailableMemory(
    singleMemoryPool ? totalBytes : hostShareBytes,
    capacity.usableSystemRamGb,
    capacity.usableSystemRamKnown,
    singleMemoryPool ? reclaimableTotal : reclaimableTotal - reclaimableGpu,
    capacity.systemRamReserveDeficitGb,
  );
  const hostPressured =
    usableHostFit === "exceeds" || usableHostFit === "tight";
  const gpuFit = rawGpuFit === "fits" && gpuPressured ? "tight" : rawGpuFit;
  const hostShareFit: MemoryFitVerdict =
    singleMemoryPool || estimate.moeOffloadUnmodelled
      ? "unknown"
      : classifyMemoryFit(hostShareBytes, capacity.systemRamCapacityGb);
  const combinedFit = classifyMemoryFit(
    totalBytes,
    capacity.totalCapacityGb,
  );
  const totalFit = worseMemoryFit(combinedFit, hostShareFit);
  const bounded =
    !estimate.kvEstimable ||
    estimate.drafterKvUnsized ||
    estimate.adaptersUnsized;
  return {
    cpuOnly,
    rawGpuFit,
    gpuFit,
    freeGpuFit,
    gpuPressured,
    hostShareBytes,
    usableHostFit,
    hostPressured,
    hostShareFit,
    totalFit,
    bounded,
    prefix: bounded ? "≥ " : "",
    advisory: resolveMemoryAdvisory(estimate, {
      cpuOnly,
      singleMemoryPool,
      totalFit,
      combinedFit,
      hostShareFit,
      gpuFit,
      rawGpuFit,
      gpuPressured,
      gpuMostlyFree,
      floorFitsFree,
      hostPressured,
      contextShrinks,
    }, tr),
  };
}

interface AdvisoryVerdicts {
  cpuOnly?: boolean;
  singleMemoryPool: boolean;
  totalFit: MemoryFitVerdict;
  combinedFit: MemoryFitVerdict;
  hostShareFit: MemoryFitVerdict;
  gpuFit: MemoryFitVerdict;
  rawGpuFit: MemoryFitVerdict;
  gpuPressured: boolean;
  gpuMostlyFree?: boolean;
  floorFitsFree?: boolean;
  hostPressured: boolean;
  contextShrinks: boolean;
}

function classifyAvailableMemory(
  bytes: number,
  availableGb: number,
  known = false,
  reclaimedBytes = 0,
  reserveDeficitGb = 0,
): MemoryFitVerdict {
  if (
    !Number.isFinite(availableGb) ||
    availableGb < 0 ||
    (availableGb === 0 && !known)
  ) {
    return "unknown";
  }
  const afterUnloadGb = availableGb + Math.max(
    0,
    reclaimedBytes / 1024 ** 3 - reclaimableBytes(reserveDeficitGb),
  );
  if (known && afterUnloadGb === 0 && Number.isFinite(bytes) && bytes > 0)
    return "exceeds";
  return classifyMemoryFit(bytes, afterUnloadGb);
}

function contextShrinksAdvisory(
  estimate: MemoryFitEstimate,
  tr: MemoryTranslate,
): MemoryAdvisory {
  const nCtx = estimate.nCtx;
  return {
    tone: "muted",
    text:
      nCtx != null && Number.isFinite(nCtx) && nCtx > 0
        ? tr("modelConfigPage.memoryEstimate.advisory.contextShrinksTo", {
            count: nCtx.toLocaleString(),
          })
        : tr("modelConfigPage.memoryEstimate.advisory.contextShrinks"),
  };
}

export function resolveMemoryAdvisory(
  estimate: MemoryFitEstimate,
  verdicts: AdvisoryVerdicts,
  tr: MemoryTranslate,
): MemoryAdvisory | null {
  if (!estimate.kvEstimable) {
    return {
      tone: "warn",
      text: tr("modelConfigPage.memoryEstimate.advisory.kvUnknown"),
    };
  }
  if (estimate.drafterKvUnsized) {
    return {
      tone: "warn",
      text: tr("modelConfigPage.memoryEstimate.advisory.drafterUnsized"),
    };
  }
  if (estimate.adaptersUnsized) {
    return {
      tone: "warn",
      text: tr("modelConfigPage.memoryEstimate.advisory.adaptersUnsized"),
    };
  }
  if (estimate.moeOffloadUnmodelled && !verdicts.cpuOnly) {
    return {
      tone: "muted",
      text: tr("modelConfigPage.memoryEstimate.advisory.tensorOverride"),
    };
  }
  if (verdicts.cpuOnly) {
    if (verdicts.totalFit === "exceeds") {
      return {
        tone: "warn",
        text: tr("modelConfigPage.memoryEstimate.advisory.ramExceeds"),
      };
    }
    if (verdicts.hostPressured) {
      return {
        tone: "muted",
        text: tr("modelConfigPage.memoryEstimate.advisory.ramPressure"),
      };
    }
    return null;
  }
  if (verdicts.singleMemoryPool) {
    if (verdicts.totalFit === "exceeds") {
      return {
        tone: "warn",
        text: tr("modelConfigPage.memoryEstimate.advisory.sharedExceeds"),
      };
    }
    if (verdicts.hostPressured || verdicts.gpuPressured) {
      return {
        tone: "muted",
        text: hasContextFloor(estimate)
          ? tr("modelConfigPage.memoryEstimate.advisory.sharedPressureAuto")
          : tr("modelConfigPage.memoryEstimate.advisory.sharedPressure"),
      };
    }
    if (verdicts.contextShrinks) {
      return contextShrinksAdvisory(estimate, tr);
    }
    return null;
  }
  if (
    verdicts.combinedFit === "exceeds" ||
    (verdicts.hostShareFit === "exceeds" && verdicts.rawGpuFit === "exceeds")
  ) {
    return {
      tone: "warn",
      text: tr("modelConfigPage.memoryEstimate.advisory.combinedExceeds"),
    };
  }
  if (
    (verdicts.gpuFit === "exceeds" && verdicts.hostPressured) ||
    (verdicts.hostShareFit === "exceeds" && verdicts.gpuPressured)
  ) {
    return {
      tone: "warn",
      text: tr("modelConfigPage.memoryEstimate.advisory.bothPressured"),
    };
  }
  if (verdicts.hostShareFit === "exceeds") {
    return {
      tone: "warn",
      text: tr("modelConfigPage.memoryEstimate.advisory.hostShareExceeds"),
    };
  }
  if (verdicts.gpuFit === "exceeds") {
    if (hasContextFloor(estimate)) {
      return {
        tone: "warn",
        text: estimate.floorCanOffload
          ? tr("modelConfigPage.memoryEstimate.advisory.gpuFloorOffload")
          : tr("modelConfigPage.memoryEstimate.advisory.gpuFloorNoOffload"),
      };
    }
    return {
      tone: "warn",
      text: tr("modelConfigPage.memoryEstimate.advisory.gpuExceeds"),
    };
  }
  if (verdicts.hostPressured) {
    return {
      tone: "muted",
      text: tr("modelConfigPage.memoryEstimate.advisory.ramPressure"),
    };
  }
  if ((verdicts.rawGpuFit === "fits" || verdicts.rawGpuFit === "tight") && verdicts.gpuPressured) {
    if (verdicts.gpuMostlyFree && !(hasContextFloor(estimate) && !verdicts.floorFitsFree)) {
      return {
        tone: "muted",
        text: hasContextFloor(estimate)
          ? tr("modelConfigPage.memoryEstimate.advisory.autoResize")
          : tr("modelConfigPage.memoryEstimate.advisory.nearlyAllGpu"),
      };
    }
    return {
      tone: "muted",
      text: hasContextFloor(estimate)
        ? tr("modelConfigPage.memoryEstimate.advisory.littleVramFreeFirst")
        : estimate.perGpu?.length
          ? tr("modelConfigPage.memoryEstimate.advisory.littleVramSelected")
          : tr("modelConfigPage.memoryEstimate.advisory.littleVram"),
    };
  }
  if (verdicts.contextShrinks) {
    return contextShrinksAdvisory(estimate, tr);
  }
  return null;
}

export const NOTE_SEPARATOR = " · ";

export function mlxOffloadModePatch(
  manual: boolean,
  parts: readonly { key: "mlxPleOffload" | "mlxExpertOffload"; decided: number | null }[],
): Record<string, MlxOffload> {
  return Object.fromEntries(
    parts.map(({ key, decided }) => [key, manual ? decided || "off" : null]),
  );
}

export const MLX_OFFLOAD_SLIDER_AUTO = -5;

export function mlxOffloadSliderValue(value: MlxOffload | undefined): number {
  if (value == null) return MLX_OFFLOAD_SLIDER_AUTO;
  return value === "off" ? 0 : Math.round(value * 100);
}

export function mlxOffloadFromSlider(position: number): MlxOffload {
  if (position < 0) return null;
  return position === 0 ? "off" : position / 100;
}

/** A stale or loading estimate answers earlier settings and would pin parts off. */
export function mlxOffloadDecided(state: {
  estimate: { mlxPleOffload?: number | null; mlxExpertOffload?: number | null } | null;
  stale: boolean;
  loading: boolean;
}): { ple: number | null; experts: number | null } | null {
  if (state.stale || state.loading || !state.estimate) return null;
  return { ple: state.estimate.mlxPleOffload ?? null, experts: state.estimate.mlxExpertOffload ?? null };
}

export function mlxOffloadPercent(fraction: number): string {
  return `${Math.round(fraction * 100)}%`;
}

/** Glue items so a caption that does not fit breaks only at bullets. */
export function glueNoteItems(note: string): string {
  const items = note.split(NOTE_SEPARATOR);
  if (items.length < 2) {
    return note;
  }
  return items
    .map((item, index) => {
      const glued = item.replace(/ /g, "\u00a0");
      return index === 0 ? glued : `\u00b7\u00a0${glued}`;
    })
    .join(" ");
}

export function resolveKvNote(estimate: {
  cacheTypeKv: string | null;
  nCtx: number;
  nParallel: number;
  kvOnGpu: boolean;
}, tr: MemoryTranslate): string {
  return [
    estimate.cacheTypeKv ?? "f16",
    // Off the wire: toLocaleString() on null throws and would take the panel down.
    tr("modelConfigPage.memoryEstimate.notes.tokens", {
      count: Number.isFinite(estimate.nCtx) ? Math.max(0, estimate.nCtx).toLocaleString() : "0",
    }),
    Number.isFinite(estimate.nParallel) && estimate.nParallel > 1
      ? tr("modelConfigPage.memoryEstimate.notes.slots", { count: estimate.nParallel })
      : null,
    estimate.kvOnGpu ? null : tr("modelConfigPage.memoryEstimate.notes.hostRam"),
  ]
    .filter(Boolean)
    .join(" · ");
}

export function resolveDraftCacheNote(
  drafterRuntimeGpuBytes: number,
  drafterRuntimeBytes: number,
  tr: MemoryTranslate,
): string | undefined {
  if (!(drafterRuntimeGpuBytes > 0)) {
    return tr("modelConfigPage.memoryEstimate.notes.hostRam");
  }
  if (drafterRuntimeGpuBytes < drafterRuntimeBytes) {
    return tr("modelConfigPage.memoryEstimate.notes.onGpu", {
      amount: formatMemoryGb(drafterRuntimeGpuBytes),
    });
  }
  return undefined;
}

export function residentPlacementGpuIds(state: {
  isActiveModel: boolean;
  loadedCpuFallback: boolean;
  loadedGpuLayers: number | null | undefined;
  loadedGpuIds: readonly number[] | null | undefined;
  loadedGpuIndexKind: string | null | undefined;
  loadedSplitRatio?: readonly number[] | null;
  gpuIndexKind: string | null | undefined;
}): readonly number[] | null | undefined {
  if (!state.isActiveModel || state.loadedCpuFallback || state.loadedGpuLayers === 0) {
    return undefined;
  }
  const sameNamespace =
    state.loadedGpuIndexKind != null && state.loadedGpuIndexKind === state.gpuIndexKind;
  const ids = state.loadedGpuIds;
  if (!ids?.length || !sameNamespace) return null;
  const ratio = state.loadedSplitRatio;
  // A zero share places nothing on that card, so a reload frees nothing there.
  return ratio?.length === ids.length ? ids.filter((_, i) => ratio[i] > 0) : ids;
}
