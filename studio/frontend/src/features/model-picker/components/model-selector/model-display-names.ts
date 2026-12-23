// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

import { accountTransitionPending, browserAccountKey } from "../../../../lib/account-transition.ts";
import { looksLikeLocalPath } from "../../../../lib/local-path.ts";

/** Names the user gave to models. Display only: ids, paths, saved settings and the API never see them. */
export type ModelDisplayNames = Readonly<Record<string, string>>;
type Edits = Record<string, string | null>;

export const MODEL_DISPLAY_NAME_MAX = 80;
const KEY = "unsloth_model_display_names";
const URL = "/api/settings/model-display-names";

// Hub ids match case-insensitively; a local path keeps its case (distinct files on case-sensitive filesystems).
function nameKey(modelId: string): string {
  const id = modelId.trim();
  return looksLikeLocalPath(id) ? id : id.toLowerCase();
}

export function normalizeModelDisplayName(name: string): string {
  return [...name.replace(/\s+/g, " ").trim()].slice(0, MODEL_DISPLAY_NAME_MAX).join("").trim();
}

export function modelDisplayNameOf(
  names: ModelDisplayNames,
  modelId: string | null | undefined,
): string | undefined {
  if (!modelId) return undefined;
  const key = nameKey(modelId);
  return Object.hasOwn(names, key) ? names[key] : undefined;
}

function strings(value: unknown): Record<string, string> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  return Object.fromEntries(
    Object.entries(value).filter(([, name]) => typeof name === "string" && name !== ""),
  );
}

function withEdits(names: ModelDisplayNames, edits: Edits): ModelDisplayNames {
  return strings({ ...names, ...edits });
}

// The server owns the names. localStorage only caches them, so they show before it answers.
function readRaw(): string | null {
  try {
    return localStorage.getItem(KEY);
  } catch {
    return null;
  }
}

function readCache(): ModelDisplayNames {
  try {
    return strings(JSON.parse(readRaw() ?? "{}"));
  } catch {
    return {};
  }
}

let confirmed = readCache();
/** Renames on their way to the server, shown already and dropped if it refuses them. */
let pending: Edits = {};
let cacheStale = false;

interface ModelDisplayNamesState {
  names: ModelDisplayNames;
  /** An empty name brings back the original. False when it could not be saved, which also undoes it. */
  setName: (modelId: string, name: string) => Promise<boolean>;
}

export const useModelDisplayNamesStore = create<ModelDisplayNamesState>(() => ({
  names: confirmed,
  setName: (modelId, name) => save(nameKey(modelId), normalizeModelDisplayName(name) || null),
}));

function publish(): void {
  useModelDisplayNamesStore.setState({ names: withEdits(confirmed, pending) });
}

function confirm(names: ModelDisplayNames): void {
  confirmed = names;
  try {
    localStorage.setItem(KEY, JSON.stringify(names));
    cacheStale = false;
  } catch {
    // A full storage keeps the older copy: do not build on it.
    cacheStale = true;
  }
}

type Answer = { names: ModelDisplayNames } | "failed" | "other-account";

async function request(account: string, init?: RequestInit): Promise<Answer> {
  try {
    // Imported on first use, so the store stays importable where there is no auth module to load.
    const { authFetch, getAuthSessionEpoch } = await import("@/features/auth");
    const epoch = getAuthSessionEpoch();
    const switched = () =>
      accountTransitionPending() || browserAccountKey() !== account || getAuthSessionEpoch() !== epoch;
    if (switched()) return "other-account";
    const res = await authFetch(URL, init);
    const body = res.ok ? await res.json() : null;
    if (switched()) return "other-account";
    if (res.ok) return { names: strings(body?.names) };
    console.warn(`Syncing model names failed (${res.status})`);
  } catch (error) {
    console.warn("Syncing model names failed", error);
  }
  return "failed";
}

// One request at a time, so this tab's renames reach the server in order.
let queue: Promise<unknown> = Promise.resolve();

function enqueue<T>(task: () => Promise<T>): Promise<T> {
  const run = queue.then(task);
  queue = run;
  return run;
}

function save(key: string, name: string | null): Promise<boolean> {
  const account = browserAccountKey();
  pending = { ...pending, [key]: name };
  publish();
  return enqueue(async () => {
    const answer = await request(account, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ names: { [key]: name } }),
    });
    // A later rename of the same model stays pending.
    if (pending[key] === name) {
      pending = Object.fromEntries(Object.entries(pending).filter(([other]) => other !== key));
    }
    if (typeof answer === "object") {
      // Only this name: the answer's list can predate one another tab saved, whose event may not be here yet.
      const known = cacheStale || readRaw() === null ? confirmed : readCache();
      confirm(withEdits(known, { [key]: name }));
    }
    publish();
    return answer !== "failed";
  });
}

const HYDRATE_ATTEMPTS = 3;

/** Once per load after auth: takes the account's names from the server. */
export function hydrateModelDisplayNames(): Promise<void> {
  const account = browserAccountKey();
  return enqueue(async () => {
    for (let attempt = 0; attempt < HYDRATE_ATTEMPTS; attempt += 1) {
      const before = readRaw();
      const answer = await request(account);
      if (typeof answer !== "object") return;
      // Another tab saved a name meanwhile, which this list may predate: ask again.
      if (readRaw() !== before) continue;
      confirm(answer.names);
      publish();
      return;
    }
  });
}

if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    if (event.key !== KEY && event.key !== null) return;
    confirmed = readCache();
    publish();
  });
}
