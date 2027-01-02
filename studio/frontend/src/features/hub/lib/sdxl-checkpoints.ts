// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";
import { authFetch } from "@/features/auth/api";
import type { ImageCheckpointFile } from "../download-manager/required-assets";
import { pollSignal } from "./abort-signals.ts";
import { IMAGE_CHECKPOINT_PATH_RE, type ModelSizeInfo } from "./dataset-size";
import { hubTokenHeader } from "./hub-token-header";

// Keep only confirmed header verdicts.
const headers = new WeakMap<ModelSizeInfo, Map<string, boolean>>();

// Packed repositories keep the parts of a model in folders of these names.
const PART_FOLDER_RE =
  /(?:^|\/)(?:text[-_ ]?encoders?|clip(?:_vision)?|vae(?:_approx)?|loras?|audio_encoders?|controlnet|(?:latent_)?upscale_models|embeddings|tokenizer|model_patches|style_models)\//i;
const MODEL_FOLDER_RE = /(?:^|\/)(?:diffusion_models|unet|checkpoints|transformer)\//i;
const MIN_MODEL_BYTES = 1e9;
const MAX_UNTAGGED_HEADERS = 40;
// Without an image model among the first ones, the rest of an untagged repository is not read.
const FIRST_UNTAGGED_HEADERS = 12;
// Download waits for the answers: a slow Hub must not hold it back where there was no list before.
const UNTAGGED_TIMEOUT_MS = 10_000;

/** The files whose header is worth a read, no more than a limit when the Hub does not say that it is an image model. */
export function headersToRead(info: ModelSizeInfo, untagged: boolean): ImageCheckpointFile[] {
  const files = (info.imageCheckpointCandidates ?? []).filter(
    ({ filename, bytes }) => (bytes ?? MIN_MODEL_BYTES) >= MIN_MODEL_BYTES && !PART_FOLDER_RE.test(filename),
  );
  if (!untagged) return files;
  const isModel = (file: ImageCheckpointFile) => MODEL_FOLDER_RE.test(file.filename);
  return [...files.filter(isModel), ...files.filter((f) => !isModel(f))].slice(0, MAX_UNTAGGED_HEADERS);
}

export async function confirmedSdxlCheckpoints(
  repoId: string,
  info: ModelSizeInfo,
  token: string | undefined,
  parent: AbortSignal,
  untagged = false,
): Promise<ImageCheckpointFile[]> {
  const candidates = headersToRead(info, untagged);
  const isConfirmed = ({ filename }: ImageCheckpointFile) => verdicts.get(filename) === true;
  const { signal, dispose } = untagged
    ? pollSignal(parent, UNTAGGED_TIMEOUT_MS)
    : { signal: parent, dispose: () => {} };
  const verdicts = headers.get(info) ?? new Map<string, boolean>();
  headers.set(info, verdicts);
  const unchecked = candidates.filter(({ filename }) => !verdicts.has(filename));
  for (let i = 0; i < unchecked.length; i += 4) {
    if (signal.aborted || (untagged && i >= FIRST_UNTAGGED_HEADERS && !candidates.some(isConfirmed))) break;
    await Promise.all(unchecked.slice(i, i + 4).map(async ({ filename }) => {
      const query = new URLSearchParams({ repo_id: repoId, filename });
      if (info.revision) query.set("revision", info.revision);
      try {
        const res = await authFetch(`/api/hub/sdxl-checkpoint?${query}`, {
          headers: hubTokenHeader(token),
          signal,
        });
        if (res.ok) {
          const verdict: unknown = await res.json();
          if (typeof verdict === "boolean") verdicts.set(filename, verdict);
        }
      } catch {
        // Stays retryable.
      }
    }));
  }
  dispose();
  return (info.imageCheckpointCandidates ?? []).filter(isConfirmed);
}

// Else offline Run falls back to a pipeline pick.
const STORAGE_KEY = "unsloth.hub.sdxlCheckpoints";
const MAX_REPOS = 50;

const listeners = new Set<() => void>();
let read: { raw: string | null; files: Record<string, ImageCheckpointFile[]> } | undefined;

function readRemembered(): Record<string, ImageCheckpointFile[]> {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (read && read.raw === raw) return read.files;
    const parsed: unknown = JSON.parse(raw ?? "{}");
    const files = parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, ImageCheckpointFile[]>)
      : {};
    read = { raw, files };
    return files;
  } catch {
    return {};
  }
}

export function rememberSdxlCheckpoints(repoId: string, files: ImageCheckpointFile[]): void {
  const key = repoId.toLowerCase();
  const next = { ...readRemembered() };
  delete next[key];
  next[key] = files;
  const keys = Object.keys(next);
  for (const old of keys.slice(0, Math.max(0, keys.length - MAX_REPOS))) delete next[old];
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // No storage: online works.
  }
  for (const listener of listeners) listener();
}

export function rememberedSdxlCheckpoints(repoId: string): ImageCheckpointFile[] | undefined {
  const files = readRemembered()[repoId.toLowerCase()];
  return Array.isArray(files)
    ? files.filter((f) => typeof f?.filename === "string" && IMAGE_CHECKPOINT_PATH_RE.test(f.filename))
    : undefined;
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => void listeners.delete(listener);
}

/** The page that runs files of this repository, known from their headers once it was opened. */
export function useHeaderPage(repoId: string | null | undefined): "images" | undefined {
  return useSyncExternalStore(subscribe, () =>
    repoId && rememberedSdxlCheckpoints(repoId)?.length ? "images" : undefined,
  );
}
