// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { SttModel } from "./voice-settings-store";

export interface SttDownloadRequest {
  model: SttModel;
  ggufVariant?: string | null;
  /** Switch to local STT only after confirm. */
  selectLocalEngine?: boolean;
}

interface SttDownloadPromptState {
  pending: SttDownloadRequest | null;
  requestDownload: (request: SttDownloadRequest) => void;
  dismiss: () => void;
}

export const useSttDownloadPromptStore = create<SttDownloadPromptState>(
  (set) => ({
    pending: null,
    requestDownload: (pending) => set({ pending }),
    dismiss: () => set({ pending: null }),
  }),
);

export function requestSttDownload(
  model: SttModel,
  options?: Omit<SttDownloadRequest, "model">,
): void {
  useSttDownloadPromptStore.getState().requestDownload({ model, ...options });
}
