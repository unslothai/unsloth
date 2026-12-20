// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// These routes render nothing, so a route preload fetched no page code: beforeLoad starts it, lazy() reuses it.

function once<T>(load: () => Promise<T>): () => Promise<T> {
  let pending: Promise<T> | null = null;
  return () => {
    pending ??= load().catch((error: unknown) => {
      // A failed chunk is fetched again next time, as a fresh lazy() would.
      pending = null;
      throw error;
    });
    return pending;
  };
}

export const loadImagesPage = once(() => import("@/features/images"));
export const loadVideoPage = once(() => import("@/features/video"));
export const loadAudioPage = once(() => import("@/features/audio"));

export function preloadPage(load: () => Promise<unknown>): void {
  load().catch(() => undefined);
}
