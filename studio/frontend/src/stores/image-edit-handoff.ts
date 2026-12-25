// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth";

export type ImageEditTool = "transform" | "inpaint" | "extend" | "upscale" | "reference";

// The Images page may mount later or sit off-route, so the source waits here until taken.
interface ImageEditSource {
  dataUrl: string;
  galleryId?: string;
  /** The tool to open it in; omitted, whichever one follows instructions. */
  tool?: ImageEditTool;
}

interface ImageEditHandoffState {
  pending: ImageEditSource | null;
  offer: (dataUrl: string, galleryId?: string, tool?: ImageEditTool) => void;
  take: () => ImageEditSource | null;
}

export const useImageEditHandoffStore = create<ImageEditHandoffState>(
  (set, get) => ({
    pending: null,
    offer: (dataUrl, galleryId, tool) => set({ pending: { dataUrl, galleryId, tool } }),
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
