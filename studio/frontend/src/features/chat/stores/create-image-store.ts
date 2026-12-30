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

/** Skips a Windows drive path's colon. */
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

/** What Auto would not load by itself: the 16-bit model, or a GGUF on a named engine. */
export type GeneratorBuild = "full" | "diffusers" | "sd_cpp";

export interface CreateImageState {
  enabled: boolean;
  generator: string | null;
  generatorBuild?: GeneratorBuild | null;
  generatorLabel?: string | null;
  askBeforePaid: boolean;
  setAskBeforePaid: (ask: boolean) => void;
  setEnabled: (enabled: boolean) => void;
  /** Without a `build` the one of the same generator stays. */
  setGenerator: (generator: string | null, label?: string | null, build?: GeneratorBuild | null) => void;
}

export const useCreateImageStore = create<CreateImageState>()(
  persist(
    (set) => ({
      enabled: false,
      generator: null,
      askBeforePaid: true,
      setAskBeforePaid: (askBeforePaid) => set({ askBeforePaid }),
      setEnabled: (enabled) => set({ enabled }),
      setGenerator: (generator, generatorLabel = null, build) =>
        set((s) => ({
          generator,
          generatorLabel,
          generatorBuild: build === undefined && s.generator === generator ? s.generatorBuild : (build ?? null),
        })),
    }),
    { name: CREATE_IMAGE_STORAGE_KEY, version: 1 },
  ),
);

syncAcrossWindows(useCreateImageStore);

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
  /** The 16-bit model where Studio would take a smaller build. */
  fullModel?: boolean;
  engine?: "diffusers" | "sd_cpp";
};

export interface CreateImageConfirmState {
  pending: CreateImagePick | null;
  /** A download for an older pick finishes without loading it. */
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
