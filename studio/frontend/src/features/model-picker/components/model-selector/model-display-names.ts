// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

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

function strings(value: unknown, allowNull = false): Edits {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  return Object.fromEntries(
    Object.entries(value).filter(
      ([, name]) => (typeof name === "string" && name !== "") || (allowNull && name === null),
    ),
  );
}

function withEdits(names: ModelDisplayNames, edits: Edits): ModelDisplayNames {
  return strings({ ...names, ...edits }) as Record<string, string>;
}

interface Mirror {
  names: ModelDisplayNames;
  /** Edits the server has not confirmed, so a reload while offline does not lose them. */
  unsaved: Edits;
}

function readRaw(): string | null {
  try {
    return localStorage.getItem(KEY);
  } catch {
    return null;
  }
}

function readLocal(): Mirror {
  try {
    const raw = JSON.parse(readRaw() ?? "{}");
    return { names: strings(raw?.names) as Record<string, string>, unsaved: strings(raw?.unsaved, true) };
  } catch {
    return { names: {}, unsaved: {} };
  }
}

/** Every write starts here: another tab may have written since its storage event last reached this one. */
function current(): Mirror {
  return readRaw() === null ? useModelDisplayNamesStore.getState() : readLocal();
}

interface ModelDisplayNamesState extends Mirror {
  /** An empty name brings back the original. */
  setName: (modelId: string, name: string) => void;
}

export const useModelDisplayNamesStore = create<ModelDisplayNamesState>(() => ({
  ...readLocal(),
  setName: (modelId, name) => {
    const edit = { [nameKey(modelId)]: normalizeModelDisplayName(name) || null };
    const { names, unsaved } = current();
    commit(withEdits(names, edit), { ...unsaved, ...edit });
    toSend = { ...toSend, ...edit };
    void save();
  },
}));

// This tab's own share of `unsaved`: resending another tab's edit could undo its next one.
let toSend: Edits = {};

function commit(names: ModelDisplayNames, unsaved: Edits): void {
  useModelDisplayNamesStore.setState({ names, unsaved });
  try {
    localStorage.setItem(KEY, JSON.stringify({ names, unsaved }));
  } catch {
    // Unavailable storage: the server copy still has them.
  }
}

async function request(init?: RequestInit): Promise<ModelDisplayNames | null> {
  try {
    // Imported on first use, so the store stays importable where there is no auth module to load.
    const { authFetch } = await import("@/features/auth");
    const res = await authFetch(URL, init);
    if (res.ok) return strings((await res.json())?.names) as Record<string, string>;
    console.warn(`Syncing model names failed (${res.status})`);
  } catch (error) {
    console.warn("Syncing model names failed", error);
  }
  return null;
}

function without(edits: Edits, sent: Edits): Edits {
  return Object.fromEntries(
    Object.entries(edits).filter(([key, name]) => !(Object.hasOwn(sent, key) && sent[key] === name)),
  );
}

// One request at a time, so this tab's edits reach the server in order.
let queue: Promise<void> = Promise.resolve();

function save(): Promise<void> {
  queue = queue.then(async () => {
    // An edit that failed earlier may have been replaced by another tab's newer name since.
    const { unsaved: waiting } = current();
    toSend = Object.fromEntries(
      Object.entries(toSend).filter(([key, name]) => waiting[key] === name),
    );
    const sent = toSend;
    if (Object.keys(sent).length === 0) return;
    const saved = await request({
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ names: sent }),
    });
    if (!saved) return;
    // The answer's list is not adopted: another tab can have saved a name since it was written.
    toSend = without(toSend, sent);
    const { names, unsaved } = current();
    // Another tab renamed the same model while this was in flight, and may have reached the server first.
    const newer = Object.fromEntries(
      Object.entries(sent)
        .filter(([key, name]) => (names[key] ?? null) !== name && !Object.hasOwn(toSend, key))
        .map(([key]) => [key, names[key] ?? null]),
    );
    toSend = { ...toSend, ...newer };
    commit(names, { ...without(unsaved, sent), ...newer });
    if (Object.keys(newer).length > 0) void save();
  });
  return queue;
}

const HYDRATE_ATTEMPTS = 3;

/** Once per load after auth: take the account's names, then send edits an earlier session could not. */
export function hydrateModelDisplayNames(): Promise<void> {
  queue = queue.then(async () => {
    toSend = { ...current().unsaved, ...toSend };
    for (let attempt = 0; attempt < HYDRATE_ATTEMPTS; attempt += 1) {
      const before = readRaw();
      const server = await request();
      if (!server) return;
      // Renamed here or in another tab meanwhile: this list may predate it, so ask again.
      if (readRaw() !== before) continue;
      const { unsaved } = current();
      commit(withEdits(server, unsaved), unsaved);
      return;
    }
  });
  return save();
}

if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    if (event.key === KEY || event.key === null) useModelDisplayNamesStore.setState(readLocal());
  });
}
