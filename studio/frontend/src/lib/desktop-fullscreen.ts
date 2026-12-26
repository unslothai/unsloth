// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

let fullscreen = false;
const listeners = new Set<() => void>();

function publish(next: boolean): void {
  if (next === fullscreen) return;
  fullscreen = next;
  for (const listener of listeners) listener();
}

export function getDesktopFullscreen(): boolean {
  return fullscreen;
}

export function subscribeDesktopFullscreen(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export async function refreshDesktopFullscreen(): Promise<void> {
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  publish(await getCurrentWindow().isFullscreen());
}

let changing = false;
const RESIZE_SETTLE_MS = 250;

export async function setDesktopFullscreen(next?: boolean): Promise<void> {
  if (changing) return;
  changing = true;
  try {
    const { getCurrentWindow } = await import("@tauri-apps/api/window");
    const win = getCurrentWindow();
    const target = next ?? !(await win.isFullscreen());
    await win.setFullscreen(target);
    // Some window managers apply it late; a resize corrects it.
    publish(target);
  } finally {
    changing = false;
  }
}

export function watchDesktopFullscreen(
  target: Window,
  keyTaken: () => boolean = () => false,
): void {
  target.addEventListener("keydown", (event) => {
    if (
      event.defaultPrevented ||
      event.code !== "F11" ||
      event.repeat ||
      event.altKey ||
      event.ctrlKey ||
      event.metaKey ||
      event.shiftKey ||
      keyTaken()
    )
      return;

    event.preventDefault();
    setDesktopFullscreen().catch((error: unknown) =>
      console.error("Could not toggle fullscreen", error),
    );
  });
  // Resize can precede the new state.
  let settle: ReturnType<typeof setTimeout> | undefined;
  target.addEventListener("resize", () => {
    clearTimeout(settle);
    settle = setTimeout(() => {
      refreshDesktopFullscreen().catch(() => undefined);
    }, RESIZE_SETTLE_MS);
  });
  refreshDesktopFullscreen().catch(() => undefined);
}
