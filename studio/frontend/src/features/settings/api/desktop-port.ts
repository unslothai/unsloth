// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const DEFAULT_DESKTOP_PORT = 8888;

export interface DesktopPortStatus {
  /** null is Auto. */
  port: number | null;
  envOverride: string | null;
  restartRequired: boolean;
}

/** Empty is Auto; the shell also refuses ports whose fallback range browsers block. */
export function parseDesktopPort(text: string): number | null | undefined {
  const value = text.trim();
  if (!value) return null;
  if (!/^\d{4,5}$/.test(value)) return undefined;
  const port = Number(value);
  return port >= 1024 && port <= 65515 ? port : undefined;
}

export async function loadDesktopPort(): Promise<DesktopPortStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<DesktopPortStatus>("get_desktop_port");
}

export async function updateDesktopPort(
  port: number | null,
): Promise<DesktopPortStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<DesktopPortStatus>("set_desktop_port", { port });
}
