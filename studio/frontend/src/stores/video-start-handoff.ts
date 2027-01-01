// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth";

export interface VideoStart {
  dataUrl: string;
  prompt?: string;
  /** The saved clip whose last frame this is. */
  clipId?: string;
}

interface VideoStartHandoffState {
  pending: VideoStart | null;
  offer: (start: VideoStart) => void;
  take: () => VideoStart | null;
}

export const useVideoStartHandoffStore = create<VideoStartHandoffState>((set, get) => ({
  pending: null,
  offer: (start) => set({ pending: start }),
  take: () => {
    const pending = get().pending;
    if (pending) set({ pending: null });
    return pending;
  },
}));

if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    useVideoStartHandoffStore.setState({ pending: null });
  });
}
