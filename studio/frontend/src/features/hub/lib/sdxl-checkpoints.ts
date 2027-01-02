// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";
import { authFetch } from "@/features/auth/api";
import type { ImageCheckpointFile } from "../download-manager/required-assets";
import { pollSignal } from "./abort-signals.ts";
import { IMAGE_CHECKPOINT_PATH_RE, type ModelSizeInfo } from "./dataset-size";
import { hubTokenHeader } from "./hub-token-header";

type Page = NonNullable<ImageCheckpointFile["page"]>;
const headers = new WeakMap<ModelSizeInfo, Map<string, Page | null>>();
const completeChecks = new WeakSet<ModelSizeInfo>();

const PART_FOLDER_RE =
  /(?:^|\/)(?:text[-_ ]?encoders?|clip(?:_vision)?|vae(?:_approx)?s?|loras?|audio[-_ ]?encoders?|controlnets?|(?:latent_)?upscale_models|embeddings?|tokenizers?|model_patches|style_models)\//i;
const MODEL_FOLDER_RE = /(?:^|\/)(?:diffusion_models|unet|checkpoints|transformer)\//i;
const TEXT_TO_VIDEO_RE = /(?<![a-z])ti?2v(?![a-z])/i;
const MIN_MODEL_BYTES = 1e9;
const MAX_UNTAGGED_HEADERS = 40;
const FIRST_UNTAGGED_HEADERS = 12;
const UNTAGGED_TIMEOUT_MS = 10_000;

export function headersToRead(info: ModelSizeInfo, untagged: boolean): ImageCheckpointFile[] {
  const files = (info.imageCheckpointCandidates ?? []).filter(
    ({ filename, bytes }) => (bytes ?? MIN_MODEL_BYTES) >= MIN_MODEL_BYTES && !PART_FOLDER_RE.test(filename),
  );
  if (!untagged) return files;
  // Few headers are read, so the likely ones come first: text to video by name, model folders, then the top folder.
  const place = ({ filename }: ImageCheckpointFile) =>
    (TEXT_TO_VIDEO_RE.test(filename) ? 0 : 100) + (MODEL_FOLDER_RE.test(filename) ? 0 : filename.split("/").length);
  return files.sort((a, b) => place(a) - place(b)).slice(0, MAX_UNTAGGED_HEADERS);
}

export function confirmedCheckComplete(info: ModelSizeInfo): boolean {
  return completeChecks.has(info);
}

export async function confirmedSdxlCheckpoints(
  repoId: string,
  info: ModelSizeInfo,
  token: string | undefined,
  parent: AbortSignal,
  untagged = false,
  /** Only files for this page; without one, for the page of the first file that loads. */
  wanted?: Page,
): Promise<ImageCheckpointFile[]> {
  const candidates = headersToRead(info, untagged);
  const verdicts = headers.get(info) ?? new Map<string, Page | null>();
  headers.set(info, verdicts);
  const isConfirmed = ({ filename }: ImageCheckpointFile) => {
    const page = verdicts.get(filename);
    return page != null && (wanted === undefined || page === wanted);
  };
  const { signal, dispose } = untagged
    ? pollSignal(parent, UNTAGGED_TIMEOUT_MS)
    : { signal: parent, dispose: () => {} };
  let failed = false;
  try {
    const unchecked = candidates.filter(({ filename }) => !verdicts.has(filename));
    const alreadyChecked = candidates.length - unchecked.length;
    for (let i = 0; i < unchecked.length; ) {
      if (signal.aborted) break;
      const limit = untagged && !candidates.some(isConfirmed)
        ? FIRST_UNTAGGED_HEADERS - (alreadyChecked + i)
        : 4;
      if (limit <= 0) break;
      const batch = unchecked.slice(i, i + Math.min(4, limit));
      i += batch.length;
      await Promise.all(batch.map(async ({ filename }) => {
        const query = new URLSearchParams({ repo_id: repoId, filename });
        if (info.revision) query.set("revision", info.revision);
        try {
          const res = await authFetch(`/api/hub/checkpoint-page?${query}`, {
            headers: hubTokenHeader(token),
            signal,
          });
          if (res.ok) {
            const verdict: unknown = await res.json();
            if (verdict === null || verdict === "images" || verdict === "video") {
              verdicts.set(filename, verdict);
              return;
            }
          }
          failed = true;
        } catch {
          failed = true;
        }
      }));
    }
    if (!signal.aborted && !failed) completeChecks.add(info);
  } finally {
    dispose();
  }
  const confirmed = (info.imageCheckpointCandidates ?? [])
    .filter(isConfirmed)
    .map((file) => ({ ...file, page: verdicts.get(file.filename) ?? undefined }));
  return confirmed.filter((file) => file.page === confirmed[0].page);
}

// Else offline Run falls back to a pipeline pick.
const STORAGE_KEY = "unsloth.hub.sdxlCheckpoints";
const MAX_REPOS = 50;

interface RememberedEntry {
  files: ImageCheckpointFile[];
  revision?: string;
}

const listeners = new Set<() => void>();
let read: {
  storage: Storage;
  raw: string | null;
  entries: Record<string, RememberedEntry>;
} | undefined;
let memory: Record<string, RememberedEntry> | undefined;

function parseEntry(raw: unknown): RememberedEntry | null {
  if (Array.isArray(raw)) return { files: raw as ImageCheckpointFile[] };
  if (!raw || typeof raw !== "object") return null;
  const { files, revision } = raw as { files?: unknown; revision?: unknown };
  if (!Array.isArray(files)) return null;
  return {
    files: files as ImageCheckpointFile[],
    ...(typeof revision === "string" && revision ? { revision } : {}),
  };
}

function parseStorage(raw: string | null): Record<string, RememberedEntry> {
  const parsed: unknown = JSON.parse(raw ?? "{}");
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
  const entries: Record<string, RememberedEntry> = {};
  for (const [key, value] of Object.entries(parsed)) {
    const entry = parseEntry(value);
    if (entry) entries[key] = entry;
  }
  return entries;
}

function readRemembered(): Record<string, RememberedEntry> {
  try {
    const storage = window.localStorage;
    const raw = storage.getItem(STORAGE_KEY);
    if (read && read.storage === storage && read.raw === raw) {
      return memory ?? read.entries;
    }
    memory = undefined;
    const entries = parseStorage(raw);
    read = { storage, raw, entries };
    return entries;
  } catch {
    return memory ?? {};
  }
}

function writeRemembered(next: Record<string, RememberedEntry>): void {
  const serialized = JSON.stringify(next);
  try {
    const storage = window.localStorage;
    storage.setItem(STORAGE_KEY, serialized);
    read = { storage, raw: serialized, entries: next };
    memory = undefined;
  } catch {
    memory = next;
  }
  for (const listener of listeners) listener();
}

export function rememberSdxlCheckpoints(
  repoId: string,
  files: ImageCheckpointFile[],
  revision?: string,
): void {
  const key = repoId.toLowerCase();
  const next = { ...readRemembered() };
  delete next[key];
  if (files.length) {
    next[key] = revision ? { files, revision } : { files };
    const keys = Object.keys(next);
    for (const old of keys.slice(0, Math.max(0, keys.length - MAX_REPOS))) delete next[old];
  }
  writeRemembered(next);
}

export function forgetSdxlCheckpoints(repoId: string, unlessRevision?: string): void {
  const key = repoId.toLowerCase();
  const current = readRemembered();
  const entry = current[key];
  if (!entry) return;
  if (unlessRevision && entry.revision === unlessRevision) return;
  const next = { ...current };
  delete next[key];
  writeRemembered(next);
}

export function rememberedSdxlCheckpoints(
  repoId: string,
  revision?: string,
): ImageCheckpointFile[] | undefined {
  const entry = readRemembered()[repoId.toLowerCase()];
  if (!entry) return undefined;
  if (revision && entry.revision !== revision) return undefined;
  return entry.files.filter(
    (f) => typeof f?.filename === "string" && IMAGE_CHECKPOINT_PATH_RE.test(f.filename),
  );
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => void listeners.delete(listener);
}

export function useHeaderPage(
  repoId: string | null | undefined,
  revision?: string,
): Page | undefined {
  return useSyncExternalStore(
    subscribe,
    () => {
      const first = repoId ? rememberedSdxlCheckpoints(repoId, revision)?.[0] : undefined;
      return first && (first.page ?? "images");
    },
    () => undefined,
  );
}
