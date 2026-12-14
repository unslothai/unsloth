// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../../lib/sync-across-windows.ts";

export const CREATE_IMAGE_STORAGE_KEY = "unsloth_create_image_mode";

export interface CreateImageState {
  enabled: boolean;
  setEnabled: (enabled: boolean) => void;
}

export const useCreateImageStore = create<CreateImageState>()(
  persist(
    (set) => ({
      enabled: false,
      setEnabled: (enabled) => set({ enabled }),
    }),
    { name: CREATE_IMAGE_STORAGE_KEY, version: 1 },
  ),
);

syncAcrossWindows(useCreateImageStore);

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
  quant?: string;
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
