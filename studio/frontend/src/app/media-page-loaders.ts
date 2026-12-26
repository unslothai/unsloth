// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// lazy() reuses beforeLoad's load.

function once<T>(load: () => Promise<T>): () => Promise<T> {
  let pending: Promise<T> | null = null;
  return () => {
    pending ??= load().catch((error: unknown) => {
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
