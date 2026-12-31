// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type MediaOffers, offersOf } from "../../lib/media-offers.ts";
import { studioPageForTask } from "../hub/lib/unsloth-support.ts";
import {
  type HostClass,
  curatedArtifactIsOfferable,
  hostIsGgufOnly,
  hostRunsDenseQuant,
  offerKindOf,
} from "../model-picker/components/model-selector/host-artifact-policy.ts";
import { leadingMediaGguf } from "../model-picker/components/model-selector/leading-gguf.ts";
import { curatedPickerFit } from "../model-picker/components/model-selector/media-picker-fit.ts";
import {
  type CatalogGroup,
  type DeviceBudget,
  type ModelArtifact,
  classifyMediaGgufFit,
  groupForRepoId,
  inOfferOrder,
  pickDefaultArtifact,
} from "../model-picker/components/model-selector/model-catalog.ts";
import {
  type MergedMediaCatalog,
  type RecommendedSettings,
  type StarterEntry,
  type StarterFile,
  type StarterVariant,
  lookupRecommendedSettings,
} from "./media-catalog.ts";

export interface StarterHost {
  hostClass: HostClass;
  budgetKnown: boolean;
  budget: DeviceBudget & {
    hostPooledMemory?: boolean;
    /** Keyed by lower-case repo id. */
    mediaGgufMaxGb?: Readonly<Record<string, number>>;
    /** Set where only Vulkan reaches the card; 0 when its size is unread. */
    vulkanCardGb?: number;
    /** False for a chip that shares the RAM. */
    vulkanCardHasOwnMemory?: boolean;
  };
  isMac: boolean;
  mediaOffers?: MediaOffers | null;
}

export interface StarterDownloads {
  repos: ReadonlySet<string>;
  variants: Readonly<Record<string, readonly StarterVariant[]>>;
}

export const NO_STARTER_DOWNLOADS: StarterDownloads = { repos: new Set(), variants: {} };

export interface StarterOption {
  id: string;
  meta: {
    source: "hub";
    isLora: false;
    isGguf: boolean;
    isDownloaded: boolean;
    ggufVariant?: string;
    ggufFilename?: string;
    expectedBytes?: number;
  };
  modelName: string;
  downloaded: boolean;
  downloadBytes: number | null;
  usesSystemMemory: boolean;
  settings: RecommendedSettings | null;
}

export interface StarterCard {
  entry: StarterEntry;
  option: StarterOption;
}

type LicenseLimit = { scope: StarterEntry["scope"]; model: string; files: readonly StarterFile[]; note: string };

type Pick = Omit<StarterOption, "modelName" | "settings">;

/** The quant in the name of a file of the same checkpoint as the starter's. A listing's own `quant` can be the whole path (LTX-2.5). */
function quantOfFile(filename: string, starter: StarterVariant): string | undefined {
  const checkpoint = starter.filename.slice(0, starter.filename.lastIndexOf(starter.quant));
  if (!filename.toLowerCase().startsWith(checkpoint.toLowerCase())) return undefined;
  return filename.slice(checkpoint.length).match(/^((?:UD-)?\w+)\.gguf$/i)?.[1];
}

function quantsOnDisk(file: StarterFile | undefined, downloads: StarterDownloads): StarterVariant[] {
  const wanted = file?.variants?.[0];
  if (!file || !wanted) return [];
  const onDisk = downloads.variants[file.repoId.toLowerCase()] ?? [];
  return onDisk.filter((v) => quantOfFile(v.filename, wanted));
}

function takesFastFp8(artifact: ModelArtifact, host: StarterHost): boolean {
  const model = offersOf(host.mediaOffers, artifact.repoId);
  return model
    ? offerKindOf(artifact, model.offers) === "fast_fp8"
    : hostRunsDenseQuant(host.hostClass);
}

function densePick(
  artifact: ModelArtifact,
  file: StarterFile | undefined,
  catalog: CatalogGroup[],
  host: StarterHost,
  downloaded: boolean,
): Pick | null {
  const fit = curatedPickerFit(artifact.repoId, catalog, host.budget);
  if (!fit?.fits) return null;
  const quantised = takesFastFp8(artifact, host) ? file?.quantisedDownloadBytes : undefined;
  return {
    id: artifact.repoId,
    meta: { source: "hub", isLora: false, isGguf: false, isDownloaded: downloaded },
    downloaded,
    downloadBytes: quantised ?? file?.downloadBytes ?? null,
    usesSystemMemory: fit.status === "offload",
  };
}

function ggufPick(
  repoId: string,
  file: StarterFile | undefined,
  scope: StarterEntry["scope"],
  host: StarterHost,
  onDisk: readonly StarterVariant[],
): Pick | null {
  const { gpuGb, systemRamGb, hostPooledMemory } = host.budget;
  if (gpuGb <= 0 && systemRamGb <= 0) return null;
  const fitOf = (bytes: number) => classifyMediaGgufFit(bytes, gpuGb, hostPooledMemory ? 0 : systemRamGb);
  const torchFree = host.hostClass === "torch-free" ? file?.torchFreeCompanionBytes : undefined;
  const companions = torchFree ?? file?.companionBytes ?? 0;
  if (fitOf(companions) === "oom") return null;
  // One memory pool holds the model and its companions together; with a card they load in turn.
  const onVulkanCard = scope === "image" && host.budget.vulkanCardHasOwnMemory === true;
  const pooled = host.isMac || Boolean(hostPooledMemory) || (gpuGb <= 0 && !onVulkanCard);
  const largestGb = host.budget.mediaGgufMaxGb?.[repoId.toLowerCase()] ?? Number.POSITIVE_INFINITY;
  const listed = file?.variants ?? [];
  const sized = (variants: readonly StarterVariant[], downloaded: boolean) =>
    variants
      .filter((v) => v.sizeBytes / 1024 ** 3 <= largestGb)
      .map((v) => ({
        quant: quantOfFile(v.filename, listed[0]) ?? v.quant,
        variant: v.quant,
        filename: v.filename,
        size_bytes: v.sizeBytes,
        download_size_bytes: pooled ? v.sizeBytes + companions : undefined,
        downloaded,
      }));
  const needOf = (v: { size_bytes: number }) => v.size_bytes + (pooled ? companions : 0);
  // The model list asks the same function, so both offer the same file.
  const pick = leadingMediaGguf(
    repoId,
    [...sized(onDisk, true), ...sized(listed.filter((v) => !onDisk.some((d) => d.filename === v.filename)), false)],
    listed[0]?.quant ?? null,
    scope === "image",
    {
      gpuGb,
      systemRamGb,
      hostPooledMemory: Boolean(hostPooledMemory),
      budgetKnown: host.budgetKnown,
      isMac: host.isMac,
      vulkanCardGb: host.budget.vulkanCardGb,
    },
  );
  if (!pick || fitOf(needOf(pick)) === "oom") return null;
  const { downloaded } = pick;
  return {
    id: repoId,
    meta: {
      source: "hub",
      isLora: false,
      isGguf: true,
      isDownloaded: downloaded,
      ggufVariant: pick.variant,
      ggufFilename: pick.filename,
      expectedBytes: pick.size_bytes,
    },
    downloaded,
    downloadBytes: pick.size_bytes + companions,
    usesSystemMemory: fitOf(needOf(pick)) === "partial",
  };
}

function denseOnDisk(artifact: ModelArtifact, host: StarterHost, downloads: StarterDownloads): boolean {
  const ids = [
    artifact.repoId,
    artifact.fetchedFrom,
    takesFastFp8(artifact, host) ? artifact.prequantRepo : undefined,
  ];
  return ids.some((id) => id !== undefined && downloads.repos.has(id.toLowerCase()));
}

function chooseFromGroup(
  entry: StarterEntry,
  group: CatalogGroup,
  catalog: MergedMediaCatalog,
  host: StarterHost,
  downloads: StarterDownloads,
): StarterOption | null {
  const rows = catalog[entry.scope];
  const fileFor = (repoId: string) =>
    entry.files.find((f) => f.repoId.toLowerCase() === repoId.toLowerCase());
  const isDownloaded = (repoId: string) => {
    const artifact = group.artifacts.find((a) => a.repoId === repoId);
    if (!artifact) return false;
    return artifact.format === "gguf"
      ? quantsOnDisk(fileFor(repoId), downloads).length > 0
      : denseOnDisk(artifact, host, downloads);
  };
  let left = group.artifacts.filter(
    (a) =>
      curatedArtifactIsOfferable(a.repoId, host.hostClass, group, host.mediaOffers) &&
      (a.format === "gguf" || !hostIsGgufOnly(host.hostClass)) &&
      (!a.gated || isDownloaded(a.repoId)),
  );
  while (left.length) {
    // The best build for this PC first; a build that is already here goes before it.
    // The offers say nothing of an FP8 checkpoint of its own (Cosmos3), so they do not order its group.
    const known = left.every((a) => !isDownloaded(a.repoId) && offersOf(host.mediaOffers, a.repoId));
    const best = known ? inOfferOrder(left, group, host.mediaOffers)[0] : undefined;
    const artifact = best ?? pickDefaultArtifact({ ...group, artifacts: left }, { ...host.budget, isDownloaded });
    const { repoId } = artifact;
    const file = fileFor(repoId);
    const pick =
      artifact.format === "gguf"
        ? ggufPick(repoId, file, entry.scope, host, quantsOnDisk(file, downloads))
        : densePick(artifact, file, rows, host, isDownloaded(repoId));
    if (pick) {
      const recipe = lookupRecommendedSettings(repoId, entry.scope, catalog, pick.meta.ggufFilename);
      return { ...pick, modelName: group.displayName, settings: recipe };
    }
    left = left.filter((a) => a !== artifact);
  }
  return null;
}

export function chooseStarter(
  entry: StarterEntry,
  catalog: MergedMediaCatalog,
  host: StarterHost,
  downloads: StarterDownloads = NO_STARTER_DOWNLOADS,
): StarterOption | null {
  if (!host.budgetKnown) return null;
  const rows = catalog[entry.scope];
  const ids = [entry.model, ...entry.files.map((file) => file.repoId)];
  for (const group of new Set(ids.map((id) => groupForRepoId(id, rows)))) {
    const option = group && chooseFromGroup(entry, group, catalog, host, downloads);
    if (option) return option;
  }
  return null;
}

export function starterCards(
  entries: readonly StarterEntry[],
  catalog: MergedMediaCatalog,
  host: StarterHost,
  downloads: StarterDownloads = NO_STARTER_DOWNLOADS,
): StarterCard[] {
  const cards = entries.flatMap((entry) => {
    const option = chooseStarter(entry, catalog, host, downloads);
    return option ? [{ entry, option }] : [];
  });
  return [...cards.filter((c) => c.option.downloaded), ...cards.filter((c) => !c.option.downloaded)];
}

const LIMITS_WITHOUT_CARD: readonly LicenseLimit[] = [
  { scope: "video", model: "MiniMaxAI/MiniMax-H3", files: [], note: "Not licensed in the US, EU, UK or South Korea." },
  { scope: "image", model: "Qwen/Qwen-Image-2.1-Turbo", files: [], note: "Not for commercial use." },
];

export function licenseNoteFor(repoId: string, catalog: MergedMediaCatalog): string | null {
  const wanted = repoId.trim().toLowerCase();
  if (!wanted) return null;
  for (const entry of [...catalog.starters, ...LIMITS_WITHOUT_CARD]) {
    if (!entry.note) continue;
    const ids = [entry.model, ...entry.files.map((file) => file.repoId)];
    if (ids.some((id) => id.toLowerCase() === wanted)) return entry.note;
    const group = groupForRepoId(repoId, catalog[entry.scope]);
    if (group && ids.some((id) => groupForRepoId(id, catalog[entry.scope]) === group)) return entry.note;
  }
  return null;
}

export function hasImageModel(
  models: readonly { task?: string | null; partial?: boolean; companion_prefetch?: boolean }[],
): boolean {
  return models.some((m) => !m.partial && !m.companion_prefetch && studioPageForTask(m.task) === "images");
}

export function promptAfterStarter(
  current: string,
  entry: StarterEntry,
  starters: readonly StarterEntry[],
): string {
  const text = current.trim();
  return !text || starters.some((s) => s.prompt === text) ? entry.prompt : current;
}
