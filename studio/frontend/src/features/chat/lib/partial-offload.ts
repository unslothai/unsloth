// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { shallow } from "zustand/shallow";
import { formatGiB } from "../../../lib/memory/format";
import type { Translate } from "./generation-progress";
import type { LoadedPlacement } from "../stores/chat-runtime-store";
import { cpuFallbackMessage } from "../utils/mmproj-fallback";
import { sharesHostMemory } from "../../../hooks/gpu-vram";
import {
  type GpuIndexKind,
  type SystemGpuDevice,
  sameGpuSelection,
} from "../../../hooks/gpu-selection";
import { ggufVariantsMatch, loadingModelId, modelIdsMatch, servedCheckpoint, withoutNamedQuant } from "../../hub/lib/model-identity";

// React-free so node:test can import it.

export interface OffloadCounts {
  offloaded?: number | null;
  total?: number | null;
  gpuMemoryMode?: string | null;
  gpuLayers?: number | null;
  offloadOverridden?: boolean | null;
  cpuFallbackReason?: string | null;
  gpuBackendUnavailable?: boolean | null;
  gpuBackendError?: string | null;
  overflowLayers?: number | null;
  expertCacheMib?: number | null;
  gpuWeightsMib?: number | null;
  hostWeightsMib?: number | null;
  /** Part of hostWeightsMib: a lookup table read from disk row by row. */
  diskTableMib?: number | null;
}

export interface OffloadCountsSource {
  offloaded_layers?: number | null;
  offload_total_layers?: number | null;
  gpu_memory_mode?: string | null;
  gpu_layers?: number | null;
  offload_overridden?: boolean | null;
  cpu_fallback_reason?: string | null;
  gpu_backend_unavailable?: boolean | null;
  gpu_backend_error?: string | null;
  overflow_layers?: number | null;
  expert_cache_mib?: number | null;
  gpu_weights_mib?: number | null;
  host_weights_mib?: number | null;
  disk_table_mib?: number | null;
}

export function offloadCountsFrom(
  response: OffloadCountsSource,
): OffloadCounts {
  return {
    offloaded: response.offloaded_layers,
    total: response.offload_total_layers,
    gpuMemoryMode: response.gpu_memory_mode,
    gpuLayers: response.gpu_layers,
    offloadOverridden: response.offload_overridden,
    cpuFallbackReason: response.cpu_fallback_reason,
    gpuBackendUnavailable: response.gpu_backend_unavailable,
    gpuBackendError: response.gpu_backend_error,
    overflowLayers: response.overflow_layers,
    expertCacheMib: response.expert_cache_mib,
    gpuWeightsMib: response.gpu_weights_mib,
    hostWeightsMib: response.host_weights_mib,
    diskTableMib: response.disk_table_mib,
  };
}

export interface OffloadWarning {
  titleSuffix: string;
  description: string;
}

function count(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0
    ? value
    : null;
}

/** GiB like the rest of the panel, or MiB under 0.1 GiB, which would otherwise print as "0.0 GiB". */
function weightAmount(mib: number): string {
  return mib < 102.4
    ? `${Math.max(1, Math.round(mib))} MiB`
    : formatGiB(mib / 1024);
}

/** Manual pins only count with gpuLayers >= 0 (Manual + Auto layers is llama.cpp's fit). */
function splitChosenByUser(counts: OffloadCounts): boolean {
  return (
    (counts.gpuMemoryMode === "manual" &&
      typeof counts.gpuLayers === "number" &&
      counts.gpuLayers >= 0) ||
    counts.offloadOverridden === true
  );
}

type ShortfallCause = "fallback" | "backend" | "noneFit" | "partial";

/** Why a load is not fully on the GPU although nothing asked for that, or `null`. A cpu_fallback_reason
 * wins over the counts: a Vulkan CPU fallback also logs 0/M, and is not a size problem. */
function shortfallCause(counts: OffloadCounts): ShortfallCause | null {
  const { offloaded, total, gpuLayers, gpuBackendUnavailable } = counts;
  if (counts.cpuFallbackReason) return "fallback";
  if (typeof offloaded !== "number" || typeof total !== "number") return null;
  if (total <= 0) return null;
  // A GPU build whose backend failed to start still logs "offloaded N/N"; its buffers are all host ones.
  const noGpuBuffers =
    count(counts.gpuWeightsMib) === 0 && (count(counts.hostWeightsMib) ?? 0) > 0;
  const onGpu = gpuBackendUnavailable && noGpuBuffers ? 0 : offloaded;
  if (onGpu >= total) return null;
  // Before the pin check: a failed GPU backend is never what was asked for.
  if (onGpu <= 0 && gpuBackendUnavailable && gpuLayers !== 0) return "backend";
  if (splitChosenByUser(counts)) return null;
  return onGpu <= 0 ? "noneFit" : "partial";
}

/** Weights only, no KV cache. Names the device, not VRAM/RAM: those are one pool on some machines. */
function weightsSentence(counts: OffloadCounts): string {
  const gpu = count(counts.gpuWeightsMib) ?? 0;
  const table = count(counts.diskTableMib) ?? 0;
  const host = (count(counts.hostWeightsMib) ?? 0) - table;
  const parts: string[] = [];
  if (gpu > 0) parts.push(`${weightAmount(gpu)} on the GPU`);
  if (host > 0) parts.push(`${weightAmount(host)} on the CPU`);
  if (table > 0) parts.push(`${weightAmount(table)} read from disk as needed (lookup table)`);
  return parts.length > 0 ? ` Model weights: ${parts.join(", ")}.` : "";
}

export function offloadWarning(counts: OffloadCounts): OffloadWarning | null {
  const { offloaded, total } = counts;
  switch (shortfallCause(counts)) {
    case "fallback": {
      // A reason this build does not know is left to the caller's own fallback wording.
      const description = cpuFallbackMessage(counts.cpuFallbackReason);
      return description ? { titleSuffix: " on CPU", description } : null;
    }
    case "backend":
      return {
        titleSuffix: ", on CPU",
        description:
          "The GPU was found but llama.cpp could not use it, so the model runs " +
          "entirely on CPU and generation will be slow. This is a backend " +
          "problem rather than a size one, so a smaller quantization will not " +
          "help. " +
          (counts.gpuBackendError
            ? `Reason: ${counts.gpuBackendError}`
            : "The llama-server log in Settings > Logs may have the reason. To " +
              "reinstall the engine, use Repair installation in Settings in the " +
              "desktop app, or re-run the Unsloth installer."),
      };
    case "noneFit":
      return {
        titleSuffix: ", on CPU",
        description: `None of the ${total} layers fit on the GPU, so the model runs entirely on CPU and generation will be slow. A smaller quantization or a shorter context may leave room on the GPU.${weightsSentence(counts)}`,
      };
    case "partial":
      return {
        titleSuffix: ", partly on CPU",
        description: `${offloaded} of ${total} layers are on the GPU. The rest run on CPU, so generation will be slower. A smaller quantization or a shorter context may let more of it fit on the GPU.${weightsSentence(counts)}`,
      };
    default:
      return null;
  }
}

/** Not a warning: --fit keeping MoE expert weights on the CPU is how a large MoE fits, far cheaper than layers. */
export function expertSpillNote(counts: OffloadCounts): string | null {
  const { offloaded, total } = counts;
  if (typeof offloaded !== "number" || typeof total !== "number") return null;
  if (total <= 0 || offloaded < total) return null;
  if (shortfallCause(counts) !== null || splitChosenByUser(counts)) return null;
  const cache = count(counts.expertCacheMib) ?? 0;
  const overflow = count(counts.overflowLayers) ?? 0;
  if (cache > 0) {
    return `All ${total} layers are on the GPU. Every expert is on the CPU, with a ${weightAmount(cache)} cache of the most used ones on the GPU.${weightsSentence(counts)}`;
  }
  if (overflow > 0) {
    return `All ${total} layers are on the GPU. The expert weights of ${overflow} ${overflow === 1 ? "layer" : "layers"} are on the CPU.${weightsSentence(counts)}`;
  }
  return null;
}

/** --fit reports its own expert spill; a Manual load says it through n_cpu_moe instead. */
export function loadedPlacementFrom(response: {
  is_gguf?: boolean | null;
  offloaded_layers?: number | null;
  offload_total_layers?: number | null;
  overflow_layers?: number | null;
  gpu_weights_mib?: number | null;
  host_weights_mib?: number | null;
  host_mapped_weights_mib?: number | null;
  disk_table_mib?: number | null;
  expert_cache_mib?: number | null;
  gpu_memory_mode?: string | null;
  gpu_layers?: number | null;
  offload_overridden?: boolean | null;
  gpu_backend_unavailable?: boolean | null;
  cpu_fallback_reason?: string | null;
  n_cpu_moe?: number | null;
  gpu_ids?: number[] | null;
}): LoadedPlacement | null {
  if (response.is_gguf === false) return null;
  const manualExperts =
    response.gpu_memory_mode === "manual" ? count(response.n_cpu_moe) : null;
  const placement: LoadedPlacement = {
    offloaded: count(response.offloaded_layers),
    total: count(response.offload_total_layers),
    overflowLayers:
      count(response.overflow_layers) ?? (manualExperts ? manualExperts : null),
    gpuWeightsMib: count(response.gpu_weights_mib),
    hostWeightsMib: count(response.host_weights_mib),
    hostMappedMib: count(response.host_mapped_weights_mib),
    diskTableMib: count(response.disk_table_mib) || null,
    expertCacheMib: count(response.expert_cache_mib) || null,
    // The toast's own verdict, so the chip warns exactly when the load toast did.
    shortfall: shortfallCause(offloadCountsFrom(response)) !== null,
    gpuIds: response.gpu_ids ?? null,
  };
  return placement.total === null &&
    placement.gpuWeightsMib === null &&
    placement.hostWeightsMib === null
    ? null
    : placement;
}

/** An overflowing layer has expert weights in RAM: all its routed experts, except --fit's first partial layer
 *  per device, which keeps only part of its FFN there, so the text says expert weights, not experts. */
function describeLayers(p: LoadedPlacement, t: Translate): string | null {
  const { offloaded, total, overflowLayers, expertCacheMib } = p;
  if (offloaded === null || total === null || total <= 0) return null;
  // A GPU build whose backend failed to start still logs "offloaded N/N"; its buffers are all host ones.
  const noGpuBuffers = p.gpuWeightsMib === 0 && (p.hostWeightsMib ?? 0) > 0;
  if (offloaded <= 0 || noGpuBuffers) return t("generationStats.placement.allOnCpu", { total });
  if (offloaded < total)
    return t("generationStats.placement.split", { gpu: offloaded, total, cpu: total - offloaded });
  if (expertCacheMib !== null && expertCacheMib > 0) {
    return t("generationStats.placement.expertCache", { total, amount: weightAmount(expertCacheMib) });
  }
  if (overflowLayers !== null && overflowLayers > 0) {
    return t(
      overflowLayers === 1
        ? "generationStats.placement.expertSpillOne"
        : "generationStats.placement.expertSpill",
      { total, count: overflowLayers },
    );
  }
  return t("generationStats.placement.allOnGpu", { total });
}

export function samePlacement(a: LoadedPlacement | null, b: LoadedPlacement | null): boolean {
  if (a === null || b === null) return a === b;
  return (
    shallow({ ...a, gpuIds: null }, { ...b, gpuIds: null }) &&
    sameGpuSelection({ ids: a.gpuIds ?? null, indexKind: null }, { ids: b.gpuIds ?? null, indexKind: null })
  );
}

export type PlacementPool = "unified" | "shared";

/** Both figures are shown: token embeddings stay in RAM even when every layer is on the GPU. On a machine whose
 *  GPU and CPU share one pool, `pool` names it and the weights are one figure. Under mmap the mapped part is named
 *  apart: the OS reads it from the file on demand, so "in RAM" would overstate what is resident. */
function describeWeights(
  gpuWeightsMib: number | null,
  hostWeightsMib: number | null,
  diskTableMib: number | null,
  pool: PlacementPool | null,
  t: Translate,
  hostMappedMib: number | null = null,
): string | null {
  const gpu = gpuWeightsMib !== null && gpuWeightsMib > 0 ? gpuWeightsMib : 0;
  const table = diskTableMib ?? 0;
  const host = Math.max(0, (hostWeightsMib ?? 0) - table);
  const parts: string[] = [];
  if (pool !== null && gpu + host > 0) {
    parts.push(
      t(
        pool === "unified"
          ? "generationStats.placement.inUnifiedMemory"
          : "generationStats.placement.inSharedMemory",
        { amount: weightAmount(gpu + host) },
      ),
    );
  } else {
    if (gpu > 0) parts.push(t("generationStats.placement.inVram", { amount: weightAmount(gpu) }));
    // The mapping holds the table too, which has its own figure below.
    const mapped = Math.min(Math.max(0, (hostMappedMib ?? 0) - table), host);
    const resident = host - mapped;
    if (resident > 0) parts.push(t("generationStats.placement.inRam", { amount: weightAmount(resident) }));
    if (mapped > 0) parts.push(t("generationStats.placement.inMapped", { amount: weightAmount(mapped) }));
  }
  if (table > 0) parts.push(t("generationStats.placement.onDisk", { amount: weightAmount(table) }));
  return parts.length > 0 ? parts.join(" · ") : null;
}

export function describePlacement(
  p: LoadedPlacement,
  t: Translate,
  pool: PlacementPool | null = null,
): { layers: string | null; memory: string | null } {
  return {
    layers: describeLayers(p, t),
    memory: describeWeights(
      p.gpuWeightsMib,
      p.hostWeightsMib,
      p.diskTableMib ?? null,
      pool,
      t,
      p.hostMappedMib ?? null,
    ),
  };
}

export interface PlacementChip {
  /** "GPU layers/total", or null when the log gave no layer count. */
  label: string | null;
  /** "warn" when the load toast warned: layers (not only MoE experts) on the CPU that nobody asked for, a failed GPU
   *  backend, or a CPU fallback. */
  tone: "neutral" | "warn";
  layers: string | null;
  memory: string | null;
  /** One line for the clipboard: the layer sentence and the weight figures. */
  summary: string;
}

/** The composer's lasting account of the load (#24609): the toast says it once, this stays while the model does. */
export function placementChip(
  p: LoadedPlacement,
  t: Translate,
  pool: PlacementPool | null = null,
): PlacementChip | null {
  const { layers, memory } = describePlacement(p, t, pool);
  if (layers === null && memory === null) return null;
  const { offloaded, total } = p;
  let label: string | null = null;
  let tone: PlacementChip["tone"] = "neutral";
  if (offloaded !== null && total !== null && total > 0) {
    // Same reading as describeLayers: a failed GPU backend still logs N/N with only host buffers.
    const noGpuBuffers = p.gpuWeightsMib === 0 && (p.hostWeightsMib ?? 0) > 0;
    const onGpu = noGpuBuffers ? 0 : Math.min(offloaded, total);
    label = `${onGpu}/${total}`;
  }
  if (p.shortfall === true) tone = "warn";
  return {
    label,
    tone,
    layers,
    memory,
    summary: [layers, memory].filter((part) => part !== null).join(" · "),
  };
}

/** The placement snapshot outlives the weights when idle unload frees them (the status sync keeps the pick and
 *  the snapshot then), so the chip shows only while the server still lists the selected model as loaded. */
export function placementResident(
  loaded: readonly { id: string; quant?: string | null; checkpoint?: string }[],
  checkpoint: string,
  variant: string | null | undefined,
): boolean {
  if (!checkpoint) return false;
  const served = servedCheckpoint(loaded, checkpoint, variant);
  return loaded.some(
    (m) => modelIdsMatch(m.checkpoint ?? m.id, served) || modelIdsMatch(m.id, served),
  );
}

/** One figure only when every GPU holding the model shares host memory: a ROCm APU beside a discrete card makes
 *  the host "unified" for fit verdicts, but a load on the discrete card has VRAM and RAM apart. Unknown residency
 *  (no device list, or a pinned id this list lacks) keeps the figures apart. */
export function placementPool({
  appleSilicon,
  devices,
  loadedGpuIds,
  loadedGpuIndexKind,
}: {
  appleSilicon: boolean;
  devices: readonly SystemGpuDevice[];
  loadedGpuIds: readonly number[] | null;
  loadedGpuIndexKind: GpuIndexKind | null;
}): PlacementPool | null {
  if (appleSilicon) return "unified";
  const pinned = loadedGpuIds !== null && loadedGpuIds.length > 0 ? loadedGpuIds : null;
  const resident = pinned
    ? devices.filter((d) => d.indexKind === loadedGpuIndexKind && pinned.includes(d.index))
    : devices;
  if (resident.length === 0 || (pinned !== null && resident.length !== pinned.length)) return null;
  return resident.every(sharesHostMemory) ? "shared" : null;
}

/** The server is bringing the selected model back, so its empty slot is not an unload. Another model's load is. */
export function selectionRecovering(
  status: { active_model: string | null; loading?: readonly string[] | null },
  checkpoint: string,
  variant: string | null | undefined,
): boolean {
  if (status.active_model) return false;
  const selected = loadingModelId(withoutNamedQuant(checkpoint, variant));
  return (status.loading ?? []).some((id) => modelIdsMatch(withoutNamedQuant(id, variant), selected));
}

/** A missing slot can return the primary model instead. Never adopt its placement. */
export function placementForSelection(
  status: Parameters<typeof loadedPlacementFrom>[0] & {
    active_model: string | null;
    model_identifier?: string | null;
    gguf_variant?: string | null;
  },
  checkpoint: string,
  variant: string | null | undefined,
): LoadedPlacement | null {
  if (!status.active_model) return null;
  const id = status.model_identifier ?? status.active_model;
  if (!modelIdsMatch(withoutNamedQuant(id, status.gguf_variant), withoutNamedQuant(checkpoint, variant))) return null;
  if (variant && status.gguf_variant && !ggufVariantsMatch(variant, status.gguf_variant)) return null;
  return loadedPlacementFrom(status);
}
