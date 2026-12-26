// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useLayoutEffect } from "react";

export const WALLPAPER_HOST_FLAGS = [
  ["data-wallpaper-ready", ":scope > .chat-wallpaper[data-ready]"],
  [
    "data-wallpaper-outline-off",
    ':scope > .chat-wallpaper[data-ready][data-outline="false"]',
  ],
  [
    "data-wallpaper-flat",
    ':scope > .chat-wallpaper[data-ready] > .chat-wallpaper-image[data-fade="false"]',
  ],
  [
    "data-wallpaper-frame-flat",
    ':scope > .chat-wallpaper[data-ready] > .chat-wallpaper-frame > .chat-wallpaper-image[data-fade="false"]',
  ],
  [
    "data-wallpaper-image",
    ":scope > .chat-wallpaper[data-ready]:not([data-glass-backdrop])",
  ],
  [
    "data-wallpaper-preview-outline-off",
    ':scope > .chat-wallpaper[data-outline="false"]',
  ],
] as const;

export function syncWallpaperHost(host: Element | null | undefined): void {
  if (!host) return;
  for (const [name, selector] of WALLPAPER_HOST_FLAGS) {
    const on = host.querySelector(selector) !== null;
    if (on !== host.hasAttribute(name)) host.toggleAttribute(name, on);
  }
}

/** A microtask lets React remove the layer first, still before paint. */
export function useWallpaperHostFlags(
  layer: RefObject<HTMLElement | null>,
): void {
  useLayoutEffect(() => {
    const host = layer.current?.parentElement;
    if (!host) return;
    syncWallpaperHost(host);
    return () => queueMicrotask(() => syncWallpaperHost(host));
  });
}
