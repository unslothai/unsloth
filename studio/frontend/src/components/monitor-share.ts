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

/** llama.cpp's cards against the cards the VRAM bar shows, by Vulkan ordinal (is_displayed_gpu).
 * An ordinal in neither set (null, unlisted) is unknown. */
export interface InferenceCards {
  /** Proven to be a card the bar shows. */
  displayed: ReadonlySet<number>;
  /** Proven not to be one (another card, an iGPU). */
  elsewhere: ReadonlySet<number>;
  /** llama.cpp runs on a backend torch does not report: none of its buffers is on the bar's cards. */
  otherBackend: boolean;
}

/** Null when llama.cpp's cards are the ones the bar shows: models are then placed by
 * residentOnGpu alone. A Vulkan build is placed per card by the backend's marks. Any other
 * inventory on a backend torch does not report ("cuda+vulkan" includes "cuda") is another card,
 * as a combined build's two ordinal spaces cannot be told apart by ordinal. */
export function displayedInferenceCards(
  systemGpu: GpuInventory | null | undefined,
  inferenceGpu: GpuInventory | null | undefined,
): InferenceCards | null {
  const inferenceBackend = inferenceGpu?.backend;
  if (inferenceBackend === "vulkan") {
    const devices = inferenceGpu?.available === false ? [] : (inferenceGpu?.devices ?? []);
    if (!devices.some((device) => device.is_displayed_gpu !== undefined)) return null;
    const displayed = new Set<number>();
    const elsewhere = new Set<number>();
    for (const device of devices) {
      if (typeof device.index !== "number") continue;
      if (device.is_displayed_gpu === true) displayed.add(device.index);
      else if (device.is_displayed_gpu === false) elsewhere.add(device.index);
    }
    return { displayed, elsewhere, otherBackend: false };
  }
  const systemBackend = systemGpu?.available ? systemGpu.backend : undefined;
  if (!systemBackend || !inferenceBackend || inferenceBackend.split("+").includes(systemBackend)) {
    return null;
  }
  return { displayed: new Set(), elsewhere: new Set(), otherBackend: true };
}

type ShareEntry = {
  id: string;
  name: string;
  label?: string;
  source?: string;
  residentMib?: number;
  residentOnGpu?: boolean;
  /** A Vulkan llama.cpp's buffer sizes in MiB by Vulkan ordinal. */
  residentVulkanMib?: Readonly<Record<string, number>>;
};

/** MiB of a chat model on llama.cpp's cards that sits on cards the bar shows, or null when that
 * is not proven: each sized card must be proven displayed (billed) or elsewhere (0), and a card
 * the inventory does not list, or a model without per-card sizes, is unknown. */
function displayedVulkanMib(entry: ShareEntry, cards: InferenceCards): number | null {
  if (cards.otherBackend) return 0;
  const sizes = entry.residentVulkanMib;
  if (!sizes) return null;
  let sum = 0;
  for (const [ordinal, mib] of Object.entries(sizes)) {
    const index = Number(ordinal);
    if (cards.displayed.has(index)) sum += mib;
    else if (!cards.elsewhere.has(index)) return null;
  }
  return sum;
}

/** `gpuOnly`: only models known to sit on the displayed GPUs. `inferenceCards`
 * (displayedInferenceCards): a chat model counts only its buffers on proven-displayed cards. */
export function modelShares(
  entries: readonly ShareEntry[],
  gpuOnly = false,
  inferenceCards: InferenceCards | null = null,
): ModelShare[] {
  // An untellable placement adds nothing here; poolSplit then leaves the VRAM bar unsplit.
  const mibOf = (entry: ShareEntry) => {
    if (!gpuOnly) return entry.residentMib ?? 0;
    if (entry.residentOnGpu === false) return 0;
    if (inferenceCards && entry.source === "chat") return displayedVulkanMib(entry, inferenceCards) ?? 0;
    return entry.residentOnGpu === true ? (entry.residentMib ?? 0) : 0;
  };
  return entries
    .filter((entry) => mibOf(entry) > 0)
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
  /** Detailed VRAM: show the engine's rest as "Unsloth app" even with no model rows (training only). */
  appOnly = false,
): MemorySegment[] {
  const parts = breakdown && (breakdown.models.length > 0 || (appOnly && breakdown.app !== null))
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
  /** displayedInferenceCards: null when llama.cpp's cards are the ones the bar shows. */
  inferenceCards: InferenceCards | null;
  processGb: number | null;
  ramUsedGb: number;
  ramTotalGb: number;
  vramUsedGb: number | null;
  vramTotalGb: number;
  /** VRAM the backend's process tree holds (driver per-process sizes); absent on WDDM, Apple, MIG. */
  vramUnslothGb?: number | null;
  /** With vramUnslothGb: break the slice into models and the engine's rest, else one slice. */
  vramDetail?: boolean;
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
  // Measured, the slice also holds training, unsized models and engine overhead (CUDA context,
  // KV cache), so the rest really is other apps. A Vulkan llama-server is not a compute process,
  // so the sized models stay the floor.
  const measuredGb = Number.isFinite(input.vramUnslothGb) ? (input.vramUnslothGb as number) : null;
  // With its cards unproven that floor is missing too, and the model would read as other apps.
  const unplaced =
    cards !== null &&
    input.entries.some(
      (entry) =>
        entry.source === "chat" &&
        entry.residentOnGpu !== false &&
        displayedVulkanMib(entry, cards) === null,
    );
  const vramUnslothGb =
    unplaced || (measuredGb === null && unsized)
      ? null
      : Math.max(measuredGb ?? 0, sum(vramModels));
  const vramShare =
    modelsInVram && vramUnslothGb !== null && input.vramUsedGb !== null
      ? memoryShare(input.vramUsedGb, input.vramTotalGb, vramUnslothGb)
      : null;
  const vramBreakdown =
    measuredGb !== null
      ? input.vramDetail
        ? modelBreakdown(vramUnslothGb, vramModels, true)
        : null
      : showBreakdown
        ? { models: vramModels, app: null }
        : null;
  const vramAppOnly = measuredGb !== null && input.vramDetail === true;
  return {
    ram: ramShare && memorySegments(ramShare, ramBreakdown),
    vram: vramShare && memorySegments(vramShare, vramBreakdown, measuredGb !== null, vramAppOnly),
    noModels: showBreakdown && input.entries.length === 0,
  };
}
