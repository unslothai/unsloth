// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A remote row may add or relabel, never relax: gates, sizes, fit tiers and host rules stay in code.

import {
  type ArtifactFormat,
  type CatalogGroup,
  IMAGE_CATALOG,
  type LoadKind,
  type ModelArtifact,
  VIDEO_CATALOG,
  artifactForRepoId,
  groupForRepoId,
} from "../model-picker/components/model-selector/model-catalog.ts";

export type MediaScope = "image" | "video";

export interface RemoteArtifact {
  repoId: string;
  format: ArtifactFormat;
  loadKind: LoadKind;
  label: string;
  filename?: string;
  approxSizeGb?: number;
  totalParams?: number;
  keywords?: string[];
  gated?: boolean;
  denseQuantable?: boolean;
}

export interface RemoteGroup {
  canonicalId: string;
  scope: MediaScope;
  displayName: string;
  description: string;
  artifacts: RemoteArtifact[];
  aliases?: string[];
  audio?: boolean;
  pinToTop?: boolean;
  torchFreeOnly?: boolean;
}

export interface RecommendedSettings {
  steps: number;
  guidance: number;
  width?: number;
  height?: number;
  note?: string;
}

export interface RemoteSettings extends RecommendedSettings {
  scope: MediaScope;
  model: string;
  file?: string;
}

export type StarterIcon = "fast" | "quality" | "edit" | "text" | "combine" | "photo" | "sound" | "video";

export interface StarterVariant {
  quant: string;
  filename: string;
  sizeBytes: number;
}

export interface StarterFile {
  repoId: string;
  downloadBytes?: number;
  quantisedDownloadBytes?: number;
  companionBytes?: number;
  torchFreeCompanionBytes?: number;
  variants?: StarterVariant[];
}

export interface StarterEntry {
  id: string;
  scope: MediaScope;
  model: string;
  title: string;
  description: string;
  prompt: string;
  icon: StarterIcon;
  files: StarterFile[];
  workflow?: "create" | "edit" | "transform" | "inpaint" | "extend" | "upscale" | "reference";
  needsImage?: boolean;
  width?: number;
  height?: number;
}

/** One built-in row of the server's list; the first match wins. */
export interface RecipeRow {
  match: string;
  steps: number;
  guidance: number;
  /** Guidance of a few-step build of this model; absent when a name hint never changes the row. */
  fastGuidance?: number;
  /** Matches the family name alone, never part of a repo or file name. */
  exact?: boolean;
  /** Matches the model or file name, never an owner or folder. */
  nameOnly?: boolean;
  /** Counts only for a model of this family. */
  family?: string;
}

export interface FastName {
  name: string;
  steps: number;
}

export interface BuiltInRecipes {
  image: {
    rows: RecipeRow[];
    sizes: { match: string; width: number; height: number }[];
    fastNames: FastName[];
  };
  video: {
    rows: RecipeRow[];
    ltx25: Record<"distilled" | "dev", { steps: number; guidance: number }>;
    fastNames: FastName[];
  };
}

export interface MediaCatalog {
  updated: string;
  groups: RemoteGroup[];
  settings: RemoteSettings[];
  starters: StarterEntry[];
  recipes?: BuiltInRecipes;
}

export const EMPTY_MEDIA_CATALOG: MediaCatalog = { updated: "", groups: [], settings: [], starters: [] };

export function parseMediaCatalog(raw: unknown): MediaCatalog | null {
  if (typeof raw !== "object" || raw === null) return null;
  const { schemaVersion, updated, groups, settings, starters, recipes } = raw as Record<string, unknown>;
  if (schemaVersion !== 1 || typeof updated !== "string") return null;
  if (!Array.isArray(groups) || !Array.isArray(settings) || !Array.isArray(starters)) return null;
  return { updated, groups, settings, starters, ...(recipes ? { recipes } : {}) } as MediaCatalog;
}

const union = (left: readonly string[] | undefined, right: readonly string[] | undefined): string[] => [
  ...new Set([...(left ?? []), ...(right ?? [])]),
];

const DEFAULT_KEYWORDS: Record<ArtifactFormat, readonly string[]> = {
  gguf: ["gguf", "quantized"],
  fp8: ["fp8", "float8"],
  "bnb-4bit": ["4bit", "bnb", "nf4", "bitsandbytes"],
  bf16: ["bf16", "safetensors", "full precision"],
};

function newArtifact(remote: RemoteArtifact): ModelArtifact {
  const { repoId, format, loadKind, label, filename, approxSizeGb, totalParams, gated } = remote;
  return {
    repoId,
    format,
    loadKind,
    label,
    keywords: union(DEFAULT_KEYWORDS[format], remote.keywords),
    ...(filename ? { filename } : {}),
    ...(approxSizeGb ? { approxSizeGb } : {}),
    ...(totalParams ? { totalParams } : {}),
    ...(gated ? { gated } : {}),
    ...(format === "bf16" ? { denseQuantable: remote.denseQuantable !== false } : {}),
  };
}

function updatedArtifact(own: ModelArtifact, remote: RemoteArtifact): ModelArtifact {
  return {
    ...own,
    label: remote.label,
    keywords: union(own.keywords, remote.keywords),
    ...(own.gated || remote.gated ? { gated: true } : {}),
    ...(own.approxSizeGb !== undefined
      ? { approxSizeGb: Math.max(own.approxSizeGb, remote.approxSizeGb ?? 0) }
      : {}),
  };
}

const sameId = (a: string | undefined, b: string) => a?.toLowerCase() === b.toLowerCase();

function mergeGroup(own: CatalogGroup | null, remote: RemoteGroup, base: CatalogGroup[]): CatalogGroup {
  const free = (id: string) => {
    const holder = groupForRepoId(id, base);
    return holder === null || holder === own;
  };
  const artifacts = [...(own?.artifacts ?? [])];
  for (const row of remote.artifacts) {
    const at = artifacts.findIndex((a) => sameId(a.repoId, row.repoId) || sameId(a.upstreamRepoId, row.repoId));
    if (at >= 0) artifacts[at] = updatedArtifact(artifacts[at], row);
    else if (free(row.repoId)) artifacts.push(newArtifact(row));
  }
  const aliases = union(own?.aliases, remote.aliases?.filter(free));
  const pinToTop = own?.pinToTop || remote.pinToTop;
  const torchFreeOnly = own ? own.torchFreeOnly : remote.torchFreeOnly;
  return {
    ...own,
    canonicalId: own?.canonicalId ?? remote.canonicalId,
    scope: remote.scope,
    displayName: remote.displayName,
    description: remote.description,
    artifacts,
    ...(aliases.length ? { aliases } : {}),
    ...(remote.audio ? { capabilities: { ...own?.capabilities, audio: true } } : {}),
    ...(pinToTop ? { pinToTop } : {}),
    ...(torchFreeOnly ? { torchFreeOnly } : {}),
  };
}

export function mergeCatalog(
  base: CatalogGroup[],
  groups: readonly RemoteGroup[],
  scope: MediaScope,
): CatalogGroup[] {
  let merged = base;
  for (const remote of groups) {
    if (remote.scope !== scope) continue;
    const own = groupForRepoId(remote.canonicalId, merged);
    const group = mergeGroup(own, remote, merged);
    if (!group.artifacts.length) continue;
    merged = own ? merged.map((g) => (g === own ? group : g)) : [...merged, group];
  }
  return merged;
}

export interface MergedMediaCatalog {
  image: CatalogGroup[];
  video: CatalogGroup[];
  settings: readonly RemoteSettings[];
  starters: readonly StarterEntry[];
  recipes?: BuiltInRecipes;
}

export function mergeMediaCatalog(remote: MediaCatalog): MergedMediaCatalog {
  return {
    image: mergeCatalog(IMAGE_CATALOG, remote.groups, "image"),
    video: mergeCatalog(VIDEO_CATALOG, remote.groups, "video"),
    settings: remote.settings,
    starters: remote.starters,
    recipes: remote.recipes,
  };
}

/** `modelId` is a repo id, or `repo/id/file`. An entry for the repo itself outranks one for its whole group. */
export function lookupRecommendedSettings(
  modelId: string,
  scope: MediaScope,
  merged: MergedMediaCatalog,
  filename?: string | null,
): RecommendedSettings | null {
  // A local folder is not a Hub id, even when it is named like one.
  if (/^([\\/~.]|[a-z]:)/i.test(modelId) || modelId.includes("\\")) return null;
  const [owner, name, ...rest] = modelId.trim().split("/");
  if (!owner || !name) return null;
  const repoId = `${owner}/${name}`;
  const file = (filename ?? rest.join("/")).toLowerCase();
  const group = artifactForRepoId(repoId, merged[scope])?.group;
  const rank = (entry: RemoteSettings): number => {
    if (entry.scope !== scope || (entry.file && !file.includes(entry.file))) return 0;
    const own = sameId(entry.model, repoId) ? 4 : group && sameId(group.canonicalId, entry.model) ? 2 : 0;
    return own && own + (entry.file ? 1 : 0);
  };
  let best: RemoteSettings | null = null;
  for (const entry of merged.settings) {
    if (rank(entry) > (best ? rank(best) : 0)) best = entry;
  }
  if (!best) return null;
  const { steps, guidance, width, height, note } = best;
  return {
    steps,
    guidance,
    ...(width && height ? { width, height } : {}),
    ...(note ? { note } : {}),
  };
}
