// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { SettingsTab } from "./stores/settings-dialog-store";

// Tabs whose every route is owner-only (installation-wide settings), so managed accounts would only
// see 403s; Sandbox is excluded: only OS sections are owner-only (SandboxTab skips them).
export const OWNER_ONLY_SETTINGS_TABS: ReadonlySet<SettingsTab> = new Set<SettingsTab>([
  "accounts",
  "resources",
  "remote-lan",
  "agent",
  "agents",
  "computer-use",
  "debugging",
]);

export function settingsTabVisible(tab: SettingsTab, isOwner: boolean): boolean {
  return isOwner || !OWNER_ONLY_SETTINGS_TABS.has(tab);
}

export function resolveSettingsTab(requested: SettingsTab, isOwner: boolean): SettingsTab {
  return settingsTabVisible(requested, isOwner) ? requested : "general";
}
