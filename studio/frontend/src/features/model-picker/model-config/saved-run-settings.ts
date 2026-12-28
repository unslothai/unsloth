// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";
import { cachedRepoConfigId, normalizeModelIdentity } from "./model-identity";
import {
  type PerModelConfig,
  type PerModelConfigSnapshot,
  deletePerModelConfigsForOverrideKeys,
  fromStoredPerModelConfig,
  isChatTemplateWithinLimit,
  modelOverrideKeyOwners,
  perModelConfigChangedSince,
  toStoredPerModelConfig,
} from "./per-model-config";

export const SAVED_RUN_SETTINGS_STORAGE_KEY =
  "unsloth_model_saved_run_settings";
export const SELECTED_RUN_SETTINGS_STORAGE_KEY =
  "unsloth_model_selected_run_settings";
export const PINNED_RUN_SETTINGS_STORAGE_KEY =
  "unsloth_model_pinned_run_settings";
export const LOADED_ONCE_RUN_SETTINGS_STORAGE_KEY =
  "unsloth_model_loaded_once_run_settings";
export const SAVED_RUN_SETTINGS_UPDATED_EVENT =
  "unsloth-saved-run-settings-updated";
export const SAVED_RUN_SETTINGS_NAME_MAX = 80;
export const SAVED_RUN_SETTINGS_PER_MODEL_MAX = 24;

export interface SavedRunSettings {
  name: string;
  savedAt: number;
  config: PerModelConfig;
}

type StoredEntry = { name: string; savedAt: number; config: unknown };
type StoredMap = Record<string, StoredEntry[]>;
/** Null means Default; absent means never chosen. */
type SelectionMap = Record<string, string | null>;

function storage(): Storage | null {
  try {
    return typeof localStorage === "undefined" ? null : localStorage;
  } catch {
    return null;
  }
}

function modelKey(modelId: string): string {
  return normalizeModelIdentity(modelId.trim());
}

function selectionKey(modelId: string, ggufVariant: string | null | undefined) {
  return JSON.stringify([
    modelKey(modelId),
    (ggufVariant ?? "").trim().toLowerCase(),
  ]);
}

function selectionPrefix(modelId: string): string {
  return `${JSON.stringify([modelKey(modelId)]).slice(0, -1)},`;
}

export function normalizeSavedRunSettingsName(name: string): string {
  return name.trim().replace(/\s+/g, " ").slice(0, SAVED_RUN_SETTINGS_NAME_MAX);
}

function sameName(a: string, b: string): boolean {
  return a.localeCompare(b, undefined, { sensitivity: "accent" }) === 0;
}

function readJson<T extends object>(key: string): T {
  const raw = storage()?.getItem(key);
  if (!raw) {
    return {} as T;
  }
  try {
    const parsed: unknown = JSON.parse(raw);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as T)
      : ({} as T);
  } catch {
    return {} as T;
  }
}

function writeJson(key: string, value: object): boolean {
  const store = storage();
  if (!store) {
    return false;
  }
  try {
    store.setItem(key, JSON.stringify(value));
  } catch {
    return false;
  }
  cache.clear();
  if (typeof window?.dispatchEvent === "function") {
    window.dispatchEvent(new Event(SAVED_RUN_SETTINGS_UPDATED_EVENT));
  }
  return true;
}

const readMap = () => readJson<StoredMap>(SAVED_RUN_SETTINGS_STORAGE_KEY);
const writeMap = (map: StoredMap) =>
  writeJson(SAVED_RUN_SETTINGS_STORAGE_KEY, map);
const readSelections = () =>
  readJson<SelectionMap>(SELECTED_RUN_SETTINGS_STORAGE_KEY);
const writeSelections = (map: SelectionMap) =>
  writeJson(SELECTED_RUN_SETTINGS_STORAGE_KEY, map);
// Keeps quant case: a lower-cased override key loses to a stale exact one.
const SELECTED_VARIANTS_STORAGE_KEY =
  "unsloth_model_selected_run_settings_variants";
const readSelectedVariants = () =>
  readJson<Record<string, string>>(SELECTED_VARIANTS_STORAGE_KEY);
const readPins = () =>
  readJson<Record<string, string>>(PINNED_RUN_SETTINGS_STORAGE_KEY);
const writePins = (map: Record<string, string>) =>
  writeJson(PINNED_RUN_SETTINGS_STORAGE_KEY, map);

function decode(entries: unknown): SavedRunSettings[] {
  if (!Array.isArray(entries)) {
    return [];
  }
  const out: SavedRunSettings[] = [];
  for (const entry of entries as StoredEntry[]) {
    const name =
      entry && typeof entry.name === "string"
        ? normalizeSavedRunSettingsName(entry.name)
        : "";
    // Future-schema records stay stored but are not offered.
    const config = name ? fromStoredPerModelConfig(entry.config) : null;
    if (config) {
      out.push({ name, savedAt: Number(entry.savedAt) || 0, config });
    }
  }
  return out.sort((a, b) => a.name.localeCompare(b.name));
}

// Stable per key between writes, as useSyncExternalStore needs.
const cache = new Map<string, SavedRunSettings[]>();

export function listSavedRunSettings(modelId: string): SavedRunSettings[] {
  const key = modelKey(modelId);
  let list = cache.get(key);
  if (!list) {
    list = decode(readMap()[key]);
    cache.set(key, list);
  }
  return list;
}

function entriesFor(map: StoredMap, key: string): StoredEntry[] {
  return Array.isArray(map[key]) ? map[key] : [];
}

function named(entry: StoredEntry | null | undefined, name: string): boolean {
  return Boolean(
    entry && typeof entry.name === "string" && sameName(entry.name, name),
  );
}

export function saveRunSettings(
  modelId: string,
  name: string,
  config: PerModelConfig,
): boolean {
  const cleanName = normalizeSavedRunSettingsName(name);
  if (
    !cleanName ||
    (typeof config.chatTemplateOverride === "string" &&
      !isChatTemplateWithinLimit(config.chatTemplateOverride))
  ) {
    return false;
  }
  const map = readMap();
  const key = modelKey(modelId);
  const kept = entriesFor(map, key).filter((entry) => !named(entry, cleanName));
  if (kept.length >= SAVED_RUN_SETTINGS_PER_MODEL_MAX) {
    return false;
  }
  map[key] = [
    ...kept,
    {
      name: cleanName,
      savedAt: Date.now(),
      config: toStoredPerModelConfig(config),
    },
  ];
  return writeMap(map);
}

export function isRunSettingsLimitReached(
  modelId: string,
  name: string,
): boolean {
  const cleanName = normalizeSavedRunSettingsName(name);
  return (
    entriesFor(readMap(), modelKey(modelId)).filter(
      (entry) => !named(entry, cleanName),
    ).length >= SAVED_RUN_SETTINGS_PER_MODEL_MAX
  );
}

function selectionsNaming(
  selections: SelectionMap,
  modelId: string,
  name: string,
): string[] {
  const prefix = selectionPrefix(modelId);
  return Object.keys(selections).filter((key) => {
    const value = selections[key];
    return (
      key.startsWith(prefix) &&
      typeof value === "string" &&
      sameName(value, name)
    );
  });
}

export function renameSavedRunSettings(
  modelId: string,
  from: string,
  to: string,
): boolean {
  const cleanName = normalizeSavedRunSettingsName(to);
  const map = readMap();
  const key = modelKey(modelId);
  const entries = entriesFor(map, key);
  const entry = entries.find((candidate) => named(candidate, from));
  if (
    !(cleanName && entry) ||
    entries.some((other) => other !== entry && named(other, cleanName))
  ) {
    return false;
  }
  entry.name = cleanName;
  if (!writeMap(map)) {
    return false;
  }
  const pins = readPins();
  const renamedPins = selectionsNaming(pins, modelId, from);
  for (const pinned of renamedPins) {
    pins[pinned] = cleanName;
  }
  if (renamedPins.length > 0) {
    writePins(pins);
  }
  const loadedOnce = readJson<LoadedOnceMap>(
    LOADED_ONCE_RUN_SETTINGS_STORAGE_KEY,
  );
  const prefix = selectionPrefix(modelId);
  const renamedOnce = Object.keys(loadedOnce).filter((once) => {
    const onceName = loadedOnce[once]?.name;
    return (
      once.startsWith(prefix) &&
      typeof onceName === "string" &&
      sameName(onceName, from)
    );
  });
  for (const once of renamedOnce) {
    loadedOnce[once] = { ...loadedOnce[once], name: cleanName };
  }
  if (renamedOnce.length > 0) {
    writeJson(LOADED_ONCE_RUN_SETTINGS_STORAGE_KEY, loadedOnce);
  }
  const selections = readSelections();
  const renamed = selectionsNaming(selections, modelId, from);
  for (const selected of renamed) {
    selections[selected] = cleanName;
  }
  return renamed.length === 0 || writeSelections(selections);
}

export function deleteSavedRunSettings(modelId: string, name: string): boolean {
  const map = readMap();
  const key = modelKey(modelId);
  const entries = entriesFor(map, key);
  const kept = entries.filter((entry) => !named(entry, name));
  if (kept.length !== entries.length) {
    if (kept.length > 0) {
      map[key] = kept;
    } else {
      delete map[key];
    }
    if (!writeMap(map)) {
      return false;
    }
  }
  const pins = readPins();
  const unpinned = selectionsNaming(pins, modelId, name);
  for (const pinned of unpinned) {
    delete pins[pinned];
  }
  if (unpinned.length > 0) {
    writePins(pins);
  }
  const selections = readSelections();
  const dropped = selectionsNaming(selections, modelId, name);
  // Null, not absent, or the remembered record is adopted back into a set.
  for (const selected of dropped) {
    selections[selected] = null;
  }
  const written = dropped.length === 0 || writeSelections(selections);
  adoptLeftBehind(modelId);
  return written;
}

// A freed slot brings in a set the cap left under one of the repo's snapshot paths.
function adoptLeftBehind(modelId: string): void {
  const to = modelKey(modelId);
  for (const key of Object.keys(readMap())) {
    const repo = key === to ? null : cachedRepoConfigId(key, null);
    if (repo && modelKey(repo) === to) {
      adoptLegacyRunSettings(modelId, key);
    }
  }
}

/** "" is a model without quants. */
export function quantsSelectingRunSettings(
  modelId: string,
  name: string,
): string[] {
  const variants = readSelectedVariants();
  return selectionsNaming(readSelections(), modelId, name).map((key) => {
    if (typeof variants[key] === "string") {
      return variants[key];
    }
    const parsed: unknown = JSON.parse(key);
    return Array.isArray(parsed) && typeof parsed[1] === "string"
      ? parsed[1]
      : "";
  });
}

export function findSavedRunSettings(
  list: readonly SavedRunSettings[],
  name: string,
): SavedRunSettings | null {
  const cleanName = normalizeSavedRunSettingsName(name);
  return cleanName
    ? (list.find((entry) => sameName(entry.name, cleanName)) ?? null)
    : null;
}

export function getSelectedRunSettings(
  modelId: string,
  ggufVariant: string | null | undefined,
): string | null | undefined {
  const value = readSelections()[selectionKey(modelId, ggufVariant)];
  return typeof value === "string" || value === null ? value : undefined;
}

export function setSelectedRunSettings(
  modelId: string,
  ggufVariant: string | null | undefined,
  name: string | null,
): boolean {
  const key = selectionKey(modelId, ggufVariant);
  const variants = readSelectedVariants();
  const spelled = (ggufVariant ?? "").trim();
  if (variants[key] !== spelled) {
    variants[key] = spelled;
    writeJson(SELECTED_VARIANTS_STORAGE_KEY, variants);
  }
  const selections = readSelections();
  if (selections[key] === name) {
    return true;
  }
  selections[key] = name;
  return writeSelections(selections);
}

/** Back on Default too: a selection left behind would show a set that no longer loads. */
export function forgetPerModelConfigsForOverrideKeys(
  overrideKeys: readonly string[],
  unchangedSince?: PerModelConfigSnapshot,
): boolean {
  const selections = readSelections();
  const pins = readPins();
  let changed = false;
  let unpinned = false;
  for (const { modelId, ggufVariant, storageKey } of modelOverrideKeyOwners(
    overrideKeys,
  )) {
    // Saved again since the forget was sent: that record keeps its set too.
    if (
      unchangedSince &&
      perModelConfigChangedSince(storageKey, unchangedSince)
    ) {
      continue;
    }
    const key = selectionKey(modelId, ggufVariant);
    if (typeof selections[key] === "string") {
      selections[key] = null;
      changed = true;
    }
    if (key in pins) {
      delete pins[key];
      unpinned = true;
    }
  }
  if (unpinned) {
    writePins(pins);
  }
  if (changed) {
    writeSelections(selections);
  }
  return deletePerModelConfigsForOverrideKeys(overrideKeys, unchangedSince);
}

// The set a one-time load used and what it sent; stored as the model stays loaded across a refresh.
type LoadedOnceMap = Record<string, { name: unknown; sent: unknown }>;

export function noteRunSettingsLoadedOnce(
  modelId: string,
  ggufVariant: string | null | undefined,
  entry: { name: string | null; sent: PerModelConfig } | null,
): void {
  const key = selectionKey(modelId, ggufVariant);
  const map = readJson<LoadedOnceMap>(LOADED_ONCE_RUN_SETTINGS_STORAGE_KEY);
  if (!entry && !(key in map)) return;
  if (entry) {
    map[key] = { name: entry.name, sent: toStoredPerModelConfig(entry.sent) };
  } else {
    delete map[key];
  }
  writeJson(LOADED_ONCE_RUN_SETTINGS_STORAGE_KEY, map);
}

export function getRunSettingsLoadedOnce(
  modelId: string,
  ggufVariant: string | null | undefined,
): { name: string | null; sent: PerModelConfig } | null {
  const entry = readJson<LoadedOnceMap>(LOADED_ONCE_RUN_SETTINGS_STORAGE_KEY)[
    selectionKey(modelId, ggufVariant)
  ];
  const sent = entry ? fromStoredPerModelConfig(entry.sent) : null;
  if (
    !entry ||
    !sent ||
    (entry.name !== null && typeof entry.name !== "string")
  ) {
    return null;
  }
  return { name: entry.name, sent };
}

export function getPinnedRunSettings(
  modelId: string,
  ggufVariant: string | null | undefined,
): string | null {
  const value = readPins()[selectionKey(modelId, ggufVariant)];
  return typeof value === "string" ? value : null;
}

export function setPinnedRunSettings(
  modelId: string,
  ggufVariant: string | null | undefined,
  name: string | null,
): boolean {
  const pins = readPins();
  const key = selectionKey(modelId, ggufVariant);
  if ((pins[key] ?? null) === name) {
    return true;
  }
  if (name === null) {
    delete pins[key];
  } else {
    pins[key] = name;
  }
  return writePins(pins);
}

export function usePinnedRunSettings(
  modelId: string,
  ggufVariant: string | null | undefined,
): string | null {
  return useSyncExternalStore(
    subscribeSavedRunSettings,
    () => getPinnedRunSettings(modelId, ggufVariant),
    () => null,
  );
}

export function newRunSettingsName(
  list: readonly SavedRunSettings[],
  modelName: string,
): string {
  const base = `${modelName} custom settings`;
  let name = withSuffix(base, "");
  for (let n = 2; findSavedRunSettings(list, name); n++) {
    name = withSuffix(base, ` ${n}`);
  }
  return name;
}

// Trims the base, not the suffix: a cut suffix would name the same set forever.
function withSuffix(base: string, suffix: string): string {
  return normalizeSavedRunSettingsName(
    `${normalizeSavedRunSettingsName(base).slice(0, SAVED_RUN_SETTINGS_NAME_MAX - suffix.length)}${suffix}`,
  );
}

/** Moves sets, selections, pins and one-time loads saved under legacyModelId to modelId; what modelId already has wins. */
export function adoptLegacyRunSettings(
  modelId: string,
  legacyModelId: string,
): boolean {
  const from = modelKey(legacyModelId);
  const to = modelKey(modelId);
  if (!from || from === to) {
    return false;
  }
  let changed = false;
  const map = readMap();
  let left: StoredEntry[] = [];
  if (from in map) {
    const kept = entriesFor(map, to);
    const room = SAVED_RUN_SETTINGS_PER_MODEL_MAX - kept.length;
    const candidates = entriesFor(map, from).filter(
      (entry) =>
        typeof entry?.name === "string" &&
        !kept.some((own) => named(own, entry.name)),
    );
    const moved = candidates.slice(0, Math.max(0, room));
    // Sets past the cap stay where they are, the only copy, until the repo has room.
    left = candidates.slice(moved.length);
    if (left.length < entriesFor(map, from).length) {
      if (moved.length > 0) {
        map[to] = [...kept, ...moved];
      }
      if (left.length > 0) {
        map[from] = left;
      } else {
        delete map[from];
      }
      changed = writeMap(map) || changed;
    }
  }
  const survivors = entriesFor(map, to);
  const inList = (list: readonly StoredEntry[], name: unknown) =>
    typeof name === "string" && list.some((entry) => named(entry, name));
  // A reference follows its set: moved with it, left with it, or dropped with a set that is gone.
  const place = (name: unknown): "move" | "stay" | "drop" =>
    name === null || inList(survivors, name)
      ? "move"
      : inList(left, name)
        ? "stay"
        : "drop";
  const prefix = selectionPrefix(legacyModelId);
  const rekey = (key: string) =>
    `${selectionPrefix(modelId)}${key.slice(prefix.length)}`;
  const move = <T>(
    read: () => Record<string, T>,
    storageKey: string,
    where: (value: T) => "move" | "stay" | "drop" = () => "move",
  ) => {
    const entries = read();
    let touched = false;
    for (const key of Object.keys(entries)) {
      if (!key.startsWith(prefix)) continue;
      const fate = where(entries[key]);
      if (fate === "stay") continue;
      if (fate === "move" && !(rekey(key) in entries)) {
        entries[rekey(key)] = entries[key];
      }
      delete entries[key];
      touched = true;
    }
    if (touched) changed = writeJson(storageKey, entries) || changed;
  };
  move(readSelections, SELECTED_RUN_SETTINGS_STORAGE_KEY, place);
  move(readSelectedVariants, SELECTED_VARIANTS_STORAGE_KEY);
  move(readPins, PINNED_RUN_SETTINGS_STORAGE_KEY, place);
  move(
    () => readJson<LoadedOnceMap>(LOADED_ONCE_RUN_SETTINGS_STORAGE_KEY),
    LOADED_ONCE_RUN_SETTINGS_STORAGE_KEY,
    (entry) => place(entry?.name),
  );
  return changed;
}

export function adoptRememberedRunSettings(
  modelId: string,
  ggufVariant: string | null | undefined,
  config: PerModelConfig,
  modelName: string,
): string | null {
  const stored = JSON.stringify(toStoredPerModelConfig(config));
  const list = listSavedRunSettings(modelId);
  let name = list.find(
    (entry) => JSON.stringify(toStoredPerModelConfig(entry.config)) === stored,
  )?.name;
  if (!name) {
    name = newRunSettingsName(list, modelName);
    if (!saveRunSettings(modelId, name, config)) {
      return null;
    }
  }
  return setSelectedRunSettings(modelId, ggufVariant, name) ? name : null;
}

export function subscribeSavedRunSettings(onChange: () => void): () => void {
  // No listener ran while unsubscribed: another tab may have written.
  cache.clear();
  const onStorage = (event: StorageEvent) => {
    if (
      event.key === null ||
      event.key === SAVED_RUN_SETTINGS_STORAGE_KEY ||
      event.key === SELECTED_RUN_SETTINGS_STORAGE_KEY ||
      event.key === PINNED_RUN_SETTINGS_STORAGE_KEY
    ) {
      cache.clear();
      onChange();
    }
  };
  window.addEventListener(SAVED_RUN_SETTINGS_UPDATED_EVENT, onChange);
  window.addEventListener("storage", onStorage);
  return () => {
    window.removeEventListener(SAVED_RUN_SETTINGS_UPDATED_EVENT, onChange);
    window.removeEventListener("storage", onStorage);
  };
}

const EMPTY: SavedRunSettings[] = [];

export function useSavedRunSettings(modelId: string): SavedRunSettings[] {
  return useSyncExternalStore(
    subscribeSavedRunSettings,
    () => listSavedRunSettings(modelId),
    () => EMPTY,
  );
}

export function useSelectedRunSettings(
  modelId: string,
  ggufVariant: string | null | undefined,
): string | null | undefined {
  return useSyncExternalStore(
    subscribeSavedRunSettings,
    () => getSelectedRunSettings(modelId, ggufVariant),
    () => undefined,
  );
}
