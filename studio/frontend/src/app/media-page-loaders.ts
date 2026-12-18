// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The Images, Video and Audio pages are lazy in the root layout and their routes render nothing, so a
// preload of the route (a hover on its sidebar row) fetched none of the page's code. Each route's
// beforeLoad starts this import without waiting on it, and the layout's lazy() reuses the promise.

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

/** For a route's beforeLoad: starts the fetch, never blocks or fails the navigation. */
export function preloadPage(load: () => Promise<unknown>): void {
  load().catch(() => undefined);
}
