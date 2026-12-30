// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// No path aliases, so node:test can import this.

import "../../../i18n/en/surfaces.ts";
import { normalizeTimestamp } from "../../../features/hub/inventory/inventory-timestamps.ts";
import { jsonEqual } from "../../../features/hub/inventory/share-rows.ts";
import { modelSearchTermsFor } from "../../../features/hub/lib/search-text.ts";
import type { TranslationKey } from "../../../i18n/messages.ts";
import {
  compactHaystackHasTerms,
  compactSearchHaystack,
} from "../../../lib/search-match.ts";

export const FAVORITES_TAB = "favorites";
export const RECOMMENDED_TAB = "recommended";
export const DEVICE_TAB = "device";
export const CONNECTED_TAB = "connected";
export const DEFAULT_PROVIDERS = [
  {
    type: "openai",
    labelKey: "composerModelPicker.empty.connectChatGpt",
    connect: "openai_codex",
  },
  {
    type: "anthropic",
    labelKey: "composerModelPicker.empty.connectAnthropic",
    connect: "anthropic",
  },
] as const satisfies readonly {
  type: string;
  labelKey: TranslationKey;
  connect: string;
}[];
export const OFF_LEVEL = "off";

export function mergeChanged<T>(
  prev: ReadonlyMap<string, T>,
  changes: Iterable<readonly [string, T | undefined]>,
): ReadonlyMap<string, T> {
  let next: Map<string, T> | null = null;
  for (const [key, value] of changes) {
    const held: ReadonlyMap<string, T> = next ?? prev;
    if (value === undefined) {
      if (held.has(key)) {
        next ??= new Map(prev);
        next.delete(key);
      }
    } else if (!(held.has(key) && jsonEqual(held.get(key), value))) {
      next ??= new Map(prev);
      next.set(key, value);
    }
  }
  return next ?? prev;
}

export type RowKind =
  | "gguf"
  | "cached"
  | "local"
  | "localGguf"
  | "loaded"
  | "hub"
  | "npu"
  | "external";

export const DEVICE_SECTIONS = [
  "unsloth",
  "other",
  "npu",
  "exported",
  "fineTuned",
  "custom",
  "lmstudio",
  "modelsDir",
] as const;
export type DeviceSection = (typeof DEVICE_SECTIONS)[number];
export type ListSection = DeviceSection | "recommended";
export const SECTION_LABEL: Record<ListSection, TranslationKey> = {
  recommended: "composerModelPicker.sections.recommended",
  unsloth: "composerModelPicker.sections.unsloth",
  other: "composerModelPicker.sections.other",
  npu: "composerModelPicker.sections.npu",
  exported: "composerModelPicker.sections.exported",
  fineTuned: "composerModelPicker.sections.fineTuned",
  custom: "composerModelPicker.sections.custom",
  lmstudio: "composerModelPicker.sections.lmstudio",
  modelsDir: "composerModelPicker.sections.modelsDir",
};

export function repoSection(id: string): DeviceSection {
  return id.trim().toLowerCase().startsWith("unsloth/") ? "unsloth" : "other";
}

export function localSection(
  source: string | undefined,
  baseModel: string | undefined,
): DeviceSection {
  if (source === "exported") {
    return "exported";
  }
  if (source === "training") {
    return "fineTuned";
  }
  if (baseModel === "LM Studio") {
    return "lmstudio";
  }
  if (baseModel === "Local models") {
    return "modelsDir";
  }
  return "custom";
}

export function orderBySection<T extends { section?: ListSection }>(
  rows: readonly T[],
): T[] {
  const order: readonly ListSection[] = DEVICE_SECTIONS;
  const rank = (row: T) => {
    const at = row.section ? order.indexOf(row.section) : -1;
    return at >= 0 ? at : order.length;
  };
  return rows
    .map((row, i) => ({ row, i }))
    .sort((a, b) => rank(a.row) - rank(b.row) || a.i - b.i)
    .map(({ row }) => row);
}

export function sectionsHaveRows(
  sections: readonly ListSection[],
  rows: readonly { section?: ListSection }[],
): boolean {
  return rows.some((row) => row.section && sections.includes(row.section));
}

export type FormatTone = "gguf" | "mlx" | "checkpoint" | "adapter";

export interface PickerRow {
  key: string;
  id: string;
  label: string;
  tab: string;
  kind: RowKind;
  format?: FormatTone;
  detail?: string;
  providerType?: string;
  providerName?: string;
  aliases?: readonly string[];
  loaded?: boolean;
  onDevice?: boolean;
  groups?: string[];
  section?: ListSection;
  sizeBytes?: number;
  rank?: number;
  updatedAt?: number;
  media?: "audio" | "images" | "video";
}

export interface LoadedCopy {
  quant: string;
  id: string;
}

export type DeviceSort = "recent" | "size" | "name";
export const DEVICE_SORT_LABEL: Record<DeviceSort, TranslationKey> = {
  recent: "composerModelPicker.sort.recent",
  size: "composerModelPicker.sort.size",
  name: "composerModelPicker.sort.name",
};
export const DEVICE_SORT_ORDER: Record<
  DeviceSort,
  { desc: TranslationKey; asc: TranslationKey }
> = {
  recent: { desc: "composerModelPicker.sort.newestFirst", asc: "composerModelPicker.sort.oldestFirst" },
  size: { desc: "composerModelPicker.sort.largestFirst", asc: "composerModelPicker.sort.smallestFirst" },
  name: { desc: "composerModelPicker.sort.zToA", asc: "composerModelPicker.sort.aToZ" },
};
export const DEVICE_SORT_DESC: Record<DeviceSort, boolean> = {
  recent: true,
  size: true,
  name: false,
};
export type FormatFilter =
  | "all"
  | "gguf"
  | "mlx"
  | "safetensors"
  | "npu"
  | "media";
export const FORMAT_FILTER_LABEL: Record<FormatFilter, TranslationKey> = {
  all: "composerModelPicker.formats.all",
  gguf: "composerModelPicker.formats.gguf",
  mlx: "composerModelPicker.formats.mlx",
  safetensors: "composerModelPicker.formats.safetensors",
  npu: "composerModelPicker.formats.npu",
  media: "composerModelPicker.formats.media",
};

export function isGenerationMedia(media: PickerRow["media"]): boolean {
  return media === "images" || media === "video";
}

export function matchesFormat(
  row: Pick<PickerRow, "format" | "kind" | "media">,
  filter: FormatFilter,
): boolean {
  if (filter === "media" || isGenerationMedia(row.media)) {
    return filter === "media" && isGenerationMedia(row.media);
  }
  switch (filter) {
    case "all":
      return true;
    case "npu":
      return row.kind === "npu";
    case "gguf":
      return row.format === "gguf";
    case "mlx":
      return row.format === "mlx";
    case "safetensors":
      return row.format === "checkpoint" || row.format === "adapter";
  }
}

export function sortDeviceRows<T extends PickerRow>(
  rows: readonly T[],
  key: DeviceSort,
  lastLoaded: (row: T) => number,
  desc: boolean = DEVICE_SORT_DESC[key],
): T[] {
  // One key order keeps the comparator transitive.
  const rankOf = (row: T) => row.rank ?? Number.MAX_SAFE_INTEGER;
  const byDate = (a: T, b: T) =>
    (b.updatedAt ?? -1) - (a.updatedAt ?? -1) ||
    rankOf(a) - rankOf(b) ||
    a.label.localeCompare(b.label);
  // Load times are ms, inventory times seconds.
  const recency = (row: T) =>
    Math.max(lastLoaded(row), normalizeTimestamp(row.updatedAt) ?? -1);
  const sorted = [...rows].sort((a, b) => {
    if (key === "name") {
      return a.label.localeCompare(b.label);
    }
    if (key === "size") {
      return (
        (b.sizeBytes ?? -1) - (a.sizeBytes ?? -1) ||
        a.label.localeCompare(b.label)
      );
    }
    return recency(b) - recency(a) || byDate(a, b);
  });
  return desc === DEVICE_SORT_DESC[key] ? sorted : sorted.reverse();
}

export function modelVersion(id: string): number[] {
  const run = /\d+(?:[.-]\d+)*/.exec(id.replace(/^.*\//, ""));
  return run ? run[0].split(/[.-]/).map(Number) : [];
}

export function sortConnectedRows<T extends PickerRow>(
  rows: readonly T[],
  isFavorite: (row: T) => boolean = () => false,
  lastUsed: (row: T) => number = () => -1,
): T[] {
  const at = new Map(rows.map((row, index) => [row, index]));
  const newer = (a: T, b: T) => {
    const va = modelVersion(a.label);
    const vb = modelVersion(b.label);
    for (let i = 0; i < Math.max(va.length, vb.length); i++) {
      const diff = (vb[i] ?? -1) - (va[i] ?? -1);
      if (diff !== 0) {
        return diff;
      }
    }
    return 0;
  };
  return [...rows].sort(
    (a, b) =>
      (a.providerName ?? "").localeCompare(b.providerName ?? "") ||
      a.tab.localeCompare(b.tab) ||
      Number(isFavorite(b)) - Number(isFavorite(a)) ||
      lastUsed(b) - lastUsed(a) ||
      newer(a, b) ||
      (at.get(a) ?? 0) - (at.get(b) ?? 0),
  );
}

const norm = (value: string | null | undefined): string =>
  (value ?? "").trim().toLowerCase();

const WINDOWS_PATH_LIKE = /^(?:[a-zA-Z]:[\\/]|\\\\|\/\/[^/\\]+[\\/][^/\\]+)/;

/** Normalize Windows paths case-insensitively and POSIX paths with exact case (stripping trailing slashes). */
export function normalizePathId(value: string | null | undefined): string {
  const trimmed = (value ?? "").trim();
  if (!trimmed) {
    return "";
  }
  if (
    WINDOWS_PATH_LIKE.test(trimmed) ||
    (!trimmed.startsWith("/") && trimmed.includes("\\"))
  ) {
    const slashed = trimmed.replaceAll("\\", "/");
    const withoutTrailing =
      slashed.length > 1 && !/^[a-zA-Z]:\/$/.test(slashed)
        ? slashed.replace(/\/+$/, "")
        : slashed;
    return withoutTrailing.toLowerCase();
  }
  if (trimmed.startsWith("/")) {
    return /^\/+$/.test(trimmed) ? trimmed : trimmed.replace(/\/+$/, "");
  }
  return trimmed.toLowerCase();
}

export function rowMatchesCheckpoint(
  row: Pick<PickerRow, "id" | "aliases">,
  checkpoint: string | null | undefined,
): boolean {
  const target = normalizePathId(checkpoint);
  if (!target) {
    return false;
  }
  if (normalizePathId(row.id) === target) {
    return true;
  }
  return (row.aliases ?? []).some((alias) => normalizePathId(alias) === target);
}

export function findChosenRow<T extends PickerRow>(
  rows: readonly T[],
  checkpoint: string | null | undefined,
): T | undefined {
  return (
    rows.find(
      (row) => row.kind !== "hub" && rowMatchesCheckpoint(row, checkpoint),
    ) ?? rows.find((row) => rowMatchesCheckpoint(row, checkpoint))
  );
}

const rowHaystacks = new WeakMap<PickerRow, string>();

function rowHaystack(row: PickerRow): string {
  let haystack = rowHaystacks.get(row);
  if (haystack === undefined) {
    haystack = compactSearchHaystack(row.label, row.id, row.providerName);
    rowHaystacks.set(row, haystack);
  }
  return haystack;
}

export function filterRows<T extends PickerRow>(
  rows: readonly T[],
  tab: string,
  query: string,
  isFavorite: (row: T) => boolean,
  /** Hub matches need no text match. */
  matched?: (row: T) => boolean,
): T[] {
  const seen = new Set<string>();
  const inTab = rows.filter((row) => {
    if (tab === FAVORITES_TAB) {
      if (!isFavorite(row) || seen.has(norm(row.id))) {
        return false;
      }
      seen.add(norm(row.id));
      return true;
    }
    return row.tab === tab || row.groups?.includes(tab) === true;
  });
  const terms = modelSearchTermsFor(query, inTab, rowHaystack);
  return inTab.filter(
    (row) =>
      terms.length === 0 ||
      matched?.(row) === true ||
      compactHaystackHasTerms(rowHaystack(row), terms),
  );
}

export function dedupeRows<T extends PickerRow>(rows: readonly T[]): T[] {
  const seen = new Set<string>();
  const out: T[] = [];
  for (const row of rows) {
    const key = normalizePathId(row.id);
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    out.push(row);
  }
  return out;
}

function normalizeDedupFormat(
  format: string | null | undefined,
  fallback: string,
): string {
  const raw = norm(format);
  if (!raw || raw === "unknown") {
    return fallback;
  }
  if (raw === "safetensors" || raw === "checkpoint") {
    return "checkpoint";
  }
  return raw;
}

/**
 * Return true when `localId` points to the same HF cache repo or snapshot as a
 * cached inventory entry (exact `repoLoadId` match, or contained within
 * `repoCachePath` on a directory boundary). Returns false when no path/load
 * identity confirms sameness (e.g. redacted/empty `cache_path` with a bare repo
 * `load_id`).
 */
export function pathMatchesCacheRepo(
  localId: string | null | undefined,
  repoLoadId: string | null | undefined,
  repoCachePath: string | null | undefined,
): boolean {
  const target = normalizePathId(localId);
  if (!target) {
    return false;
  }
  const load = normalizePathId(repoLoadId);
  if (load && target === load) {
    return true;
  }
  const cache = normalizePathId(repoCachePath);
  if (!cache) {
    return false;
  }
  const prefix = cache.endsWith("/") ? cache : `${cache}/`;
  return target === cache || target.startsWith(prefix);
}

/**
 * Suppress an inactive custom-folder HF cache row only when an equivalent cached
 * entry is demonstrably complete (`partial === false`) and matches repo ID,
 * compatible format, and strict normalized `format_variant`.
 *
 * Variant-bearing repos (`cachedGguf`, and `cachedModels` when either the
 * active row has `capabilities.requires_variant === true` or the local row has
 * `requiresVariant === true`, such as MLX precision folders) only expose
 * repo-level `partial` and `format_variant: null`, so repo-ID equality cannot
 * prove quant/variant coverage across different folders. Those rows are only
 * shadowed when `pathMatchesCacheRepo()` confirms the same cache repo or
 * snapshot path.
 */
export function isShadowedByActiveCacheRow(
  lora: {
    id?: string;
    localSource?: string;
    modelId?: string;
    modelFormat?: string;
    formatVariant?: string;
    requiresVariant?: boolean;
    isGguf?: boolean;
    isDirectGguf?: boolean;
  },
  cachedGguf: readonly {
    repo_id: string;
    load_id?: string | null;
    cache_path?: string | null;
    partial?: boolean;
    format_variant?: string | null;
  }[],
  cachedModels: readonly {
    repo_id: string;
    load_id?: string | null;
    cache_path?: string | null;
    partial?: boolean;
    model_format?: string | null;
    format_variant?: string | null;
    capabilities?: { requires_variant?: boolean } | null;
  }[],
): boolean {
  if (lora.localSource !== "hf_cache") {
    return false;
  }
  const repoId = norm(lora.modelId);
  if (!repoId) {
    return false;
  }
  const format = normalizeDedupFormat(
    lora.modelFormat,
    lora.isGguf || lora.isDirectGguf ? "gguf" : "checkpoint",
  );
  const variant = norm(lora.formatVariant);

  for (const repo of cachedGguf) {
    if (
      repo.partial === false &&
      norm(repo.repo_id) === repoId &&
      format === "gguf" &&
      norm(repo.format_variant) === variant &&
      pathMatchesCacheRepo(lora.id, repo.load_id, repo.cache_path)
    ) {
      return true;
    }
  }
  for (const repo of cachedModels) {
    const requiresVariant =
      repo.capabilities?.requires_variant === true ||
      lora.requiresVariant === true;
    if (
      repo.partial === false &&
      norm(repo.repo_id) === repoId &&
      normalizeDedupFormat(repo.model_format, "checkpoint") === format &&
      norm(repo.format_variant) === variant &&
      (!requiresVariant ||
        pathMatchesCacheRepo(lora.id, repo.load_id, repo.cache_path))
    ) {
      return true;
    }
  }
  return false;
}

/** Favorites lists each pinned quant of a repo as its own row, as the header picker did. */
export function expandQuantFavorites<
  T extends PickerRow & {
    favoriteQuant?: string;
    loadedQuant?: string | null;
    loadedId?: string;
    loadedCopies?: LoadedCopy[];
    inventoryKey?: string;
  },
>(rows: readonly T[], pinned: readonly string[]): T[] {
  return rows.flatMap((row) => {
    if (row.kind === "external") {
      return [row];
    }
    const base = norm(row.id);
    let whole = false;
    const quants: string[] = [];
    for (const key of pinned) {
      const k = norm(key);
      if (k === base) {
        whole = true;
      } else if (k.startsWith(`${base}::`)) {
        quants.push(key.slice(key.indexOf("::") + 2));
      }
    }
    if (quants.length === 0) {
      return [row];
    }
    const perQuant = quants.map((quant) => {
      const copy = row.loadedCopies?.find((c) => norm(c.quant) === norm(quant));
      return {
        ...row,
        key: `${row.key}::${quant}`,
        inventoryKey: row.key,
        favoriteQuant: quant,
        ...(row.loadedCopies
          ? {
              loaded: copy !== undefined,
              loadedQuant: copy?.quant ?? null,
              loadedId: copy?.id,
              loadedCopies: copy ? [copy] : [],
            }
          : {
              loaded:
                row.loaded === true &&
                (!row.loadedQuant || norm(row.loadedQuant) === norm(quant)),
            }),
      };
    });
    return whole ? [row, ...perQuant] : perQuant;
  });
}

export function favoritePinKey(
  pinned: readonly string[],
  id: string,
  quant?: string,
): string | null {
  const base = norm(id);
  if (quant) {
    const want = `${base}::${norm(quant)}`;
    return pinned.find((key) => norm(key) === want) ?? null;
  }
  return (
    pinned.find((key) => {
      const k = norm(key);
      return k === base || k.startsWith(`${base}::`);
    }) ?? null
  );
}

const CHAT_TASKS = new Set([
  "text-generation",
  "text2text-generation",
  "conversational",
  "image-text-to-text",
  "image-to-text",
  "visual-question-answering",
  "video-text-to-text",
  "any-to-any",
  "audio-text-to-text",
]);

export function isChatTask(task: string | null | undefined): boolean {
  const tag = norm(task);
  return tag === "" || CHAT_TASKS.has(tag);
}

export interface QuantChoice {
  quant: string;
  downloaded?: boolean;
  partial?: boolean;
}

export function downloadedQuants<T extends QuantChoice>(
  variants: readonly T[],
): T[] {
  return variants.filter((v) => v.downloaded === true && v.partial !== true);
}

export function chooseQuant<T extends QuantChoice>(
  candidates: readonly T[],
  prefer: readonly (string | null | undefined)[],
): T | undefined {
  for (const want of prefer) {
    const hit = want
      ? candidates.find((v) => norm(v.quant) === norm(want))
      : undefined;
    if (hit) {
      return hit;
    }
  }
  return candidates[0];
}

/** The quant a row's own menu acts on: its favorite, or its only one on disk. */
export function soleOnDiskVariant<T extends QuantChoice>(
  onDisk: readonly T[],
  favoriteQuant: string | null | undefined,
): T | undefined {
  if (favoriteQuant) {
    return onDisk.find((v) => norm(v.quant) === norm(favoriteQuant));
  }
  return onDisk.length === 1 ? onDisk[0] : undefined;
}

export interface SliderLevel {
  value: string;
  label: string;
}

export function effortLabel(level: string, modelId?: string | null): string {
  if (level === OFF_LEVEL) {
    return "Off";
  }
  if (level !== "xhigh") {
    return level.charAt(0).toUpperCase() + level.slice(1);
  }
  const id = norm(modelId);
  return id.startsWith("claude-opus-4-6") || id.startsWith("claude-sonnet-4-6")
    ? "Max"
    : "Extra High";
}

export function sliderLevels(
  levels: readonly string[],
  supportsOff: boolean,
  modelId?: string | null,
): SliderLevel[] {
  const out: SliderLevel[] = supportsOff
    ? [{ value: OFF_LEVEL, label: effortLabel(OFF_LEVEL) }]
    : [];
  for (const level of levels) {
    if (level === "none" && supportsOff) {
      continue;
    }
    out.push({ value: level, label: effortLabel(level, modelId) });
  }
  return out;
}

export function sliderValue(
  enabled: boolean,
  effort: string,
  supportsOff: boolean,
): string {
  if (supportsOff && (!enabled || effort === "none")) {
    return OFF_LEVEL;
  }
  return effort;
}

// Side is judged once per opening, never from panel height.
const PICKER_MIN_ROOM = 180;
export const PICKER_EDGE = 8;
export function pickerSide(
  preferred: "top" | "bottom",
  trigger: { top: number; bottom: number } | null,
  viewportHeight: number,
): "top" | "bottom" {
  if (!trigger) {
    return preferred;
  }
  const above = trigger.top - PICKER_EDGE;
  const below = viewportHeight - trigger.bottom - PICKER_EDGE;
  if (preferred === "bottom") {
    return below >= PICKER_MIN_ROOM ? "bottom" : "top";
  }
  return above < PICKER_MIN_ROOM && below > above ? "bottom" : "top";
}

export const PICKER_GAP = 8;
export function pickerMinHeight(
  innerWidth: number,
  innerHeight: number,
  zoomOut: number,
): number {
  const screenHeight = innerHeight / zoomOut;
  if (innerWidth > innerHeight && screenHeight <= 900) return 420;
  const t = Math.min(1, Math.max(0, (screenHeight - 1080) / 300));
  return Math.round(440 + 100 * t);
}

export function pickerDropOffset(
  triggerBottom: number,
  panelHeight: number,
  viewportHeight: number,
): number {
  const fits = viewportHeight - PICKER_EDGE - panelHeight - triggerBottom;
  return Math.max(PICKER_EDGE - triggerBottom, Math.min(PICKER_GAP, fits));
}

/** Mirrors --composer-picker-w (index.css) or Settings override. */
export function pickerWidth(
  viewportWidth: number,
  scale: number,
  zoomOut = 1,
  fixed: number | null = null,
): number {
  if (fixed !== null) {
    return Math.min(fixed * zoomOut, viewportWidth - 32);
  }
  return Math.min(
    520 * scale * zoomOut,
    Math.max(360 * scale, viewportWidth * 0.3),
  );
}

/** Browser zoom moves innerWidth, not outerWidth; desktop reports webview zoom. */
export function pickerZoomOut(
  innerWidth: number,
  outerWidth: number,
  webviewZoom: number | null,
): number {
  const zoom =
    webviewZoom ??
    (innerWidth > 0 && outerWidth > 0 ? outerWidth / innerWidth : 1);
  // Borders or docked devtools can read as slight zoom.
  return zoom < 0.95 ? Math.min(4, 1 / zoom) : 1;
}

/** Radix's shift is off; this slides the panel into the window. */
export function pickerAlignOffset(
  align: "start" | "end",
  trigger: { left: number; right: number } | null,
  panelWidth: number,
  viewportWidth: number,
): number {
  if (!trigger || trigger.right <= trigger.left) {
    return 0;
  }
  // PopoverContent caps width at window less 32px.
  const width = Math.min(panelWidth, viewportWidth - 32);
  const left = align === "end" ? trigger.right - width : trigger.left;
  const clamped = Math.max(
    PICKER_EDGE,
    Math.min(left, viewportWidth - PICKER_EDGE - width),
  );
  return align === "end" ? left - clamped : clamped - left;
}

// llama.cpp's stories260K test fixtures.
const TEST_FIXTURE = /stories\d+k/i;
export function isTestFixtureRepo(id: string): boolean {
  return TEST_FIXTURE.test(id);
}

/** Falling back once a search has results would show unrelated models. */
export function discoverUsesFallback(
  hubQuery: string,
  hubResultCount: number,
): boolean {
  return hubQuery === "" || hubResultCount === 0;
}

/** Dtype counts size plain checkpoints, not packed MLX weights. */
export function hubSizeIds<
  T extends { id: string; isGguf: boolean; estimatedSizeBytes?: number },
>(
  results: readonly T[],
  recommended: readonly { id: string }[],
  isMlx: (result: T) => boolean = () => true,
): string[] {
  const rows = new Set(recommended.map((m) => m.id.toLowerCase()));
  return results.flatMap((r) =>
    !r.isGguf &&
    rows.has(r.id.toLowerCase()) &&
    (!r.estimatedSizeBytes || isMlx(r))
      ? [r.id]
      : [],
  );
}

/** On Mac `chatOnly` is a guess until `chatOnlyKnown`. */
export function discoverListsCheckpoints(
  isMac: boolean,
  formatFilter: string,
  chatOnly: boolean,
  isMlx: boolean,
  servesMlx: boolean,
  chatOnlyKnown: boolean,
): boolean {
  if (isMac && chatOnlyKnown) return servesMlx;
  return isMac || (formatFilter === "safetensors" && !chatOnly && !isMlx);
}

export async function readBounded<T, R>(
  items: T[],
  workers: number,
  read: (item: T) => Promise<R>,
  onResult: (result: R) => void,
  live: () => boolean,
): Promise<void> {
  const worker = async () => {
    for (
      let item = items.shift();
      item !== undefined && live();
      item = items.shift()
    ) {
      onResult(await read(item));
    }
  };
  await Promise.all(
    Array.from({ length: Math.min(workers, items.length) }, worker),
  );
}

/** No id sends the chosen model to the host's guarded unload. */
export function ejectTargetId(
  row: { id: string; loadedId?: string; loadedCopies?: LoadedCopy[] },
  chosenId: string | undefined,
  checkpoint?: string | null,
): string | undefined {
  if (row.id !== chosenId) {
    return row.loadedId ?? row.id;
  }
  return row.loadedCopies?.every((c) => norm(c.id) !== norm(checkpoint))
    ? row.loadedId
    : undefined;
}

export function canUpdateGgufVariant(
  row: Pick<PickerRow, "kind" | "format">,
  variant: { update_available?: boolean } | undefined,
  isGguf = true,
): boolean {
  if (variant?.update_available !== true) {
    return false;
  }
  if ((row.kind === "cached" || row.kind === "hub") && row.format === "mlx") {
    return true;
  }
  return (
    isGguf &&
    (row.kind === "gguf" || (row.kind === "hub" && row.format === "gguf"))
  );
}

export function quantUpdateCachePath(
  variant: { cache_ref?: string | null; cache_path?: string | null },
  repo: { cache_path?: string | null } | undefined,
): string | undefined {
  return (
    variant.cache_ref || variant.cache_path || repo?.cache_path || undefined
  );
}

/** For local effort models, "none" means Off. */
export function isThinkingOffLevel(level: string): boolean {
  return level === OFF_LEVEL || level === "none";
}

export function mayThinkWithTools(checkpoint: string): boolean {
  return /inkling-2-mini/i.test(checkpoint);
}
