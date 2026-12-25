// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type LoadSettings = Readonly<Record<string, string | number | boolean | null | undefined>>;

/** Whether loading again would change the build. Naming what "auto" already chose, as Restore does, would not. */
export function reloadChanges(applied: LoadSettings, now: LoadSettings, engaged: LoadSettings = {}): boolean {
  return Object.keys(now).some((key) => now[key] !== applied[key] && (engaged[key] == null || now[key] !== engaged[key]));
}
