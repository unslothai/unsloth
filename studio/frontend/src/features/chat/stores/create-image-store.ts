// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../../lib/sync-across-windows.ts";
import { isExternalModelId, parseExternalModelId } from "../external-providers.ts";

export const CREATE_IMAGE_STORAGE_KEY = "unsloth_create_image_mode";

export function generatorName(repoId: string, filename?: string | null): string {
  return filename ? `${repoId}:${filename}` : repoId;
}

/** generatorName's repo half: a repo id has no colon, and a Windows drive path keeps its own. */
export function generatorRepo(generator: string): string {
  const colon = generator.indexOf(":", /^[A-Za-z]:[\\/]/.test(generator) ? 2 : 0);
  return colon < 0 ? generator : generator.slice(0, colon);
}

export function isConnectedGenerator(generator: string | null | undefined): generator is string {
  return isExternalModelId(generator);
}

export function connectedGeneratorName(state: Pick<CreateImageState, "generator" | "generatorLabel">): string | null {
  if (!isConnectedGenerator(state.generator)) return null;
  return state.generatorLabel ?? parseExternalModelId(state.generator)?.modelId ?? null;
}

export interface CreateImageState {
  enabled: boolean;
  generator: string | null;
  generatorLabel?: string | null;
  setEnabled: (enabled: boolean) => void;
  setGenerator: (generator: string | null, label?: string | null) => void;
}

export const useCreateImageStore = create<CreateImageState>()(
  persist(
    (set) => ({
      enabled: false,
      generator: null,
      setEnabled: (enabled) => set({ enabled }),
      setGenerator: (generator, generatorLabel = null) => set({ generator, generatorLabel }),
    }),
    { name: CREATE_IMAGE_STORAGE_KEY, version: 1 },
  ),
);

syncAcrossWindows(useCreateImageStore);

/** The pill takes composer room only while on, like RAG. */
export function createImagePillCount(s: Pick<CreateImageState, "enabled">): number {
  return s.enabled ? 1 : 0;
}

export interface CreateImagePickerState {
  open: boolean;
  setOpen: (open: boolean) => void;
}

export const useCreateImagePickerStore = create<CreateImagePickerState>()(
  (set) => ({
    open: false,
    setOpen: (open) => set({ open }),
  }),
);

export type CreateImagePick = {
  repoId: string;
  name: string;
  kind: "gguf" | "single_file" | "pipeline";
  filename?: string;
  displayRepoId?: string;
  quant?: string;
  replacingImage?: boolean;
};

export interface CreateImageConfirmState {
  pending: CreateImagePick | null;
  /** The newest pick; a download staged for an older one finishes without loading it. */
  latest: CreateImagePick | null;
  setPending: (pending: CreateImagePick | null) => void;
}

export const useCreateImageConfirmStore = create<CreateImageConfirmState>()(
  (set) => ({
    pending: null,
    latest: null,
    setPending: (pending) => set(pending ? { pending, latest: pending } : { pending }),
  }),
);
