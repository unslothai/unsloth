// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface MemoryShare {
  unsloth: number;
  other: number;
  free: number;
}

export interface ModelShare {
  id: string;
  name: string;
  gb: number;
  measured?: boolean;
}

export interface ModelBreakdown {
  models: ModelShare[];
  /** Null when RSS cannot tell the app apart from the models. */
  app: number | null;
}

const MIB_PER_GIB = 1024;

export function memoryShare(
  usedGb: number,
  totalGb: number,
  unslothGb: number | null,
): MemoryShare | null {
  if (!(totalGb > 0) || unslothGb === null || !Number.isFinite(unslothGb)) {
    return null;
  }
  const used = Math.min(Math.max(0, usedGb), totalGb);
  const unsloth = Math.min(Math.max(0, unslothGb), used);
  return { unsloth, other: used - unsloth, free: totalGb - used };
}

interface GpuInventory {
  backend?: string | null;
  available?: boolean;
  devices?: readonly { index?: number; is_displayed_gpu?: boolean | null }[];
}

/** llama.cpp's separate inventory against the displayed cards, by its ordinals. */
export interface InferenceCards {
  /** Matched by the backend to a displayed card (a Vulkan build beside CUDA or ROCm torch). */
  displayed: ReadonlySet<number>;
  /** Not a displayed card: marked false, or unmarked, as a cross-vendor or older inventory is. */
  elsewhere: ReadonlySet<number>;
  /** Marked null: the backend could not tell (one name, more Vulkan cards than displayed ones). */
  unplaced: ReadonlySet<number>;
  /** False when the inventory probe failed or listed nothing: no evidence about any card. */
  enumerated: boolean;
}

/** Null when llama.cpp's GPUs are the displayed inventory ("cuda+vulkan" includes "cuda"). */
export function displayedInferenceCards(
  systemGpu: GpuInventory | null | undefined,
  inferenceGpu: GpuInventory | null | undefined,
): InferenceCards | null {
  const systemBackend = systemGpu?.backend;
  const inferenceBackend = inferenceGpu?.backend;
  if (!systemBackend || !inferenceBackend) return null;
  if (inferenceBackend.split("+").includes(systemBackend)) return null;
  const devices = inferenceGpu?.devices ?? [];
  const cards = {
    displayed: new Set<number>(),
    elsewhere: new Set<number>(),
    unplaced: new Set<number>(),
    enumerated: inferenceGpu?.available !== false && devices.length > 0,
  };
  for (const device of devices) {
    if (typeof device.index !== "number") continue;
    const placement = device.is_displayed_gpu;
    (placement === true ? cards.displayed : placement === null ? cards.unplaced : cards.elsewhere).add(device.index);
  }
  return cards;
}

type ShareEntry = {
  id: string;
  name: string;
  label?: string;
  source?: string;
  residentMib?: number;
  residentOnGpu?: boolean;
  /** A Vulkan llama.cpp's buffers in MiB by Vulkan ordinal. */
  residentVulkanMib?: Readonly<Record<string, number>>;
  /** Vulkan ordinals holding buffers of a device type the probe could not read. */
  residentVulkanUntyped?: readonly number[];
};

/** MiB of a chat model on llama.cpp's separate inventory that sits on displayed cards; null when
 * that cannot be told: the inventory listed nothing, or the model may sit on a displayed card but
 * has no per-card sizes (a size from RSS), or some sit on a card the backend could not place, the
 * inventory does not list, or whose memory type is unknown. */
function displayedVulkanMib(entry: ShareEntry, cards: InferenceCards): number | null {
  if (!cards.enumerated) return null;
  // Buffers left out of the sizes as untyped make them partial, unless the card is known elsewhere.
  if ((entry.residentVulkanUntyped ?? []).some((index) => !cards.elsewhere.has(index))) return null;
  const sizes = entry.residentVulkanMib;
  if (!sizes) {
    // Every listed card is elsewhere (another vendor, an older backend): none of it is displayed.
    return cards.displayed.size === 0 && cards.unplaced.size === 0 ? 0 : null;
  }
  let sum = 0;
  for (const [ordinal, mib] of Object.entries(sizes)) {
    const index = Number(ordinal);
    if (cards.displayed.has(index)) sum += mib;
    else if (!cards.elsewhere.has(index)) return null;
  }
  return sum;
}

/** `gpuOnly`: only models known to sit on the displayed GPUs. `inferenceCards`
 * (displayedInferenceCards): a chat model on llama.cpp's separate inventory counts only its
 * buffers on those cards. */
export function modelShares(
  entries: readonly ShareEntry[],
  gpuOnly = false,
  inferenceCards: InferenceCards | null = null,
): ModelShare[] {
  // An untellable placement adds nothing here; poolSplit then leaves the VRAM bar unsplit.
  const mibOf = (entry: ShareEntry) =>
    gpuOnly && inferenceCards && entry.source === "chat"
      ? (displayedVulkanMib(entry, inferenceCards) ?? 0)
      : (entry.residentMib ?? 0);
  return entries
    .filter((entry) => mibOf(entry) > 0 && (!gpuOnly || entry.residentOnGpu === true))
    .map((entry) => ({
      id: entry.id,
      name: entry.label || entry.name.split("/").pop() || entry.name,
      gb: mibOf(entry) / MIB_PER_GIB,
      ...(entry.source === "chat" ? { measured: true } : {}),
    }))
    .sort((a, b) => b.gb - a.gb);
}

/** Metal buffers can miss RSS on Apple, so the models' own size is the floor. */
export function unslothPoolGb(
  processGb: number | null,
  modelsGb: number,
  modelsInPool: boolean,
): number | null {
  if (processGb === null || !Number.isFinite(processGb)) return null;
  return modelsInPool ? Math.max(processGb, modelsGb) : processGb;
}

export function modelBreakdown(
  unslothGb: number | null,
  models: ModelShare[],
  modelsInPool: boolean,
): ModelBreakdown {
  if (unslothGb === null || !Number.isFinite(unslothGb)) {
    return { models, app: null };
  }
  const inPool = modelsInPool ? models.reduce((sum, model) => sum + model.gb, 0) : 0;
  const app = unslothGb - inPool;
  return { models, app: app >= 0.01 ? app : null };
}

export interface MemorySegment {
  id: string;
  /** "unattributed": in use, owner unknown (VRAM, where only model weights are measured). */
  kind: "model" | "app" | "unsloth" | "other" | "unattributed" | "free";
  name?: string;
  gb: number;
}

export function memorySegments(
  share: MemoryShare,
  breakdown: ModelBreakdown | null,
  /** False on VRAM: the rest may be Unsloth's own KV cache or a training run, not other apps. */
  restIsOtherApps = true,
): MemorySegment[] {
  const parts = breakdown && breakdown.models.length > 0
    ? [
        ...breakdown.models.map((model) => ({
          id: `model:${model.id}`,
          kind: "model" as const,
          name: model.name,
          gb: model.gb,
          measured: model.measured === true,
        })),
        ...(breakdown.app !== null
          ? [{ id: "app", kind: "app" as const, gb: breakdown.app, measured: false }]
          : []),
      ]
    : null;
  // Status can be fresher than the memory sample: shrink estimates before measured rows to fit.
  const sum = (list: { gb: number }[]) => list.reduce((total, part) => total + part.gb, 0);
  const exactGb = sum(parts?.filter((part) => part.measured) ?? []);
  const restGb = sum(parts?.filter((part) => !part.measured) ?? []);
  const fit = (gb: number, room: number) => (gb > room && gb > 0 ? Math.max(0, room) / gb : 1);
  const exactScale = fit(exactGb, share.unsloth);
  const restScale = fit(restGb, share.unsloth - exactGb * exactScale);
  const unsloth: MemorySegment[] = parts
    ? parts.map(({ measured, ...part }) => ({
        ...part,
        gb: part.gb * (measured ? exactScale : restScale),
      }))
    : [{ id: "unsloth", kind: "unsloth", gb: share.unsloth }];
  return [
    ...unsloth,
    { id: "other", kind: restIsOtherApps ? "other" : "unattributed", gb: share.other },
    { id: "free", kind: "free", gb: share.free },
  ];
}

export interface PoolSplitInput {
  entries: Parameters<typeof modelShares>[0];
  showShare: boolean;
  showBreakdown: boolean;
  modelsInVram: boolean;
  /** displayedInferenceCards: null when llama.cpp runs on the displayed inventory. */
  inferenceCards: InferenceCards | null;
  processGb: number | null;
  ramUsedGb: number;
  ramTotalGb: number;
  vramUsedGb: number | null;
  vramTotalGb: number;
}

export interface PoolSplit {
  ram: MemorySegment[] | null;
  vram: MemorySegment[] | null;
  noModels: boolean;
}

export function poolSplit(input: PoolSplitInput): PoolSplit {
  const { showShare, showBreakdown, modelsInVram } = input;
  if (!showShare && !showBreakdown) return { ram: null, vram: null, noModels: false };
  const sum = (list: ModelShare[]) => list.reduce((total, model) => total + model.gb, 0);
  // On a GPU host each model goes to the pool it sits in; a proven CPU model stays in RAM.
  const vramModels = modelsInVram
    ? modelShares(input.entries, true, input.inferenceCards)
    : [];
  const ramModels = modelShares(
    modelsInVram ? input.entries.filter((entry) => entry.residentOnGpu === false) : input.entries,
  );
  const unslothRamGb = unslothPoolGb(input.processGb, sum(ramModels), true);
  const ramBreakdown =
    showBreakdown && (!modelsInVram || ramModels.length > 0)
      ? modelBreakdown(unslothRamGb, ramModels, true)
      : null;
  const ramShare =
    showShare || ramBreakdown
      ? memoryShare(input.ramUsedGb, input.ramTotalGb, unslothRamGb)
      : null;
  // An unsized or unknown-pool model would read as Unsloth holding 0 GiB of VRAM.
  const cards = input.inferenceCards;
  const unsized = input.entries.some(
    (entry) =>
      !((entry.residentMib ?? 0) > 0) ||
      // Known to be in RAM (a CPU build, an NPU): no VRAM, whatever llama.cpp's inventory says.
      (entry.residentOnGpu !== false &&
        (cards && entry.source === "chat"
          ? displayedVulkanMib(entry, cards) === null
          : typeof entry.residentOnGpu !== "boolean")),
  );
  const vramShare =
    modelsInVram && !unsized && input.vramUsedGb !== null
      ? memoryShare(input.vramUsedGb, input.vramTotalGb, sum(vramModels))
      : null;
  return {
    ram: ramShare && memorySegments(ramShare, ramBreakdown),
    vram:
      vramShare &&
      memorySegments(vramShare, showBreakdown ? { models: vramModels, app: null } : null, false),
    noModels: showBreakdown && input.entries.length === 0,
  };
}
