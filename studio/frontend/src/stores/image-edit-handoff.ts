// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth";

export type ImageEditTool = "transform" | "inpaint" | "extend" | "upscale" | "reference";

// The Images page may mount later or sit off-route, so the source waits here until taken.
interface ImageEditSource {
  dataUrl: string;
  galleryId?: string;
  tool?: ImageEditTool;
  prompt?: string;
  // Undefined, or an empty list without new words, leaves the editor's pictures alone.
  references?: string[];
}

interface ImageEditHandoffState {
  pending: ImageEditSource | null;
  offer: (dataUrl: string, galleryId?: string, tool?: ImageEditTool, prompt?: string, references?: string[]) => void;
  take: () => ImageEditSource | null;
}

export const useImageEditHandoffStore = create<ImageEditHandoffState>(
  (set, get) => ({
    pending: null,
    offer: (dataUrl, galleryId, tool, prompt, references) => set({ pending: { dataUrl, galleryId, tool, prompt, references } }),
    take: () => {
      const pending = get().pending;
      if (pending) set({ pending: null });
      return pending;
    },
  }),
);

if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    useImageEditHandoffStore.setState({ pending: null });
  });
}
