// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const FLOATING_MONITOR_EDGE_INSET = 16;
export const FLOATING_MONITOR_HANDLE_HALF_WIDTH = 4;

export function floatingMonitorHandleClearance(uiSpaceScale?: number): number {
  const scale =
    uiSpaceScale !== undefined && Number.isFinite(uiSpaceScale) && uiSpaceScale > 0
      ? uiSpaceScale
      : 1;
  return FLOATING_MONITOR_HANDLE_HALF_WIDTH * scale;
}

export const FLOATING_MONITOR_WIDTH = 256;

export interface FloatingMonitorDockState {
  isOpen: boolean;
  isMobile: boolean;
  isChatRoute: boolean;
  settingsPanelOpen: boolean;
  /** The Monitor page under it shows the same readings. */
  redundant?: boolean;
  /** Painted width; leads the stored one during a drag. */
  settingsWidth: number;
  sidebarWidth: number;
  /** <= 0 is unknown: no capacity check. */
  viewportWidth: number;
  monitorWidth?: number;
  uiSpaceScale?: number;
}

export interface FloatingMonitorLayout {
  visible: boolean;
  /** The caller keeps a suppressed monitor mounted. */
  suppressed: boolean;
  dockedBesideRunSettings: boolean;
}

export function getFloatingMonitorLayout({
  isOpen,
  isMobile,
  isChatRoute,
  settingsPanelOpen,
  redundant = false,
  settingsWidth,
  sidebarWidth,
  viewportWidth,
  monitorWidth,
  uiSpaceScale,
}: FloatingMonitorDockState): FloatingMonitorLayout {
  // Ignore stale open flags off chat routes.
  const runSettingsVisible = isChatRoute && settingsPanelOpen;
  const dockable =
    !isMobile &&
    dockedMonitorFits({
      viewportWidth,
      sidebarWidth,
      settingsWidth,
      monitorWidth,
      uiSpaceScale,
    });
  const suppressed = isOpen && (redundant || (runSettingsVisible && !dockable));

  return {
    visible: isOpen && !suppressed,
    suppressed,
    dockedBesideRunSettings: isOpen && runSettingsVisible && dockable,
  };
}

export function dockedMonitorFits({
  viewportWidth,
  sidebarWidth,
  settingsWidth,
  monitorWidth,
  uiSpaceScale,
}: {
  viewportWidth: number;
  sidebarWidth: number;
  settingsWidth: number;
  monitorWidth?: number;
  uiSpaceScale?: number;
}): boolean {
  if (!(viewportWidth > 0)) {
    return true;
  }
  const usable =
    viewportWidth - Math.max(0, sidebarWidth) - Math.max(0, settingsWidth);
  const scale =
    uiSpaceScale !== undefined && Number.isFinite(uiSpaceScale) && uiSpaceScale > 0
      ? uiSpaceScale
      : 1;
  const width =
    monitorWidth === undefined || !Number.isFinite(monitorWidth)
      ? FLOATING_MONITOR_WIDTH * scale
      : monitorWidth;
  return (
    usable >=
    width +
      FLOATING_MONITOR_EDGE_INSET * scale +
      floatingMonitorHandleClearance(scale)
  );
}

export function floatingMonitorRightInset({
  dockedBesideRunSettings,
  settingsWidth,
  uiSpaceScale = 1,
}: {
  dockedBesideRunSettings: boolean;
  settingsWidth: number;
  uiSpaceScale?: number;
}): number {
  return dockedBesideRunSettings
    ? settingsWidth + floatingMonitorHandleClearance(uiSpaceScale)
    : FLOATING_MONITOR_EDGE_INSET *
        (Number.isFinite(uiSpaceScale) && uiSpaceScale > 0 ? uiSpaceScale : 1);
}

export function floatingMonitorConstraintStyle({
  zIndex,
  dockedBesideRunSettings,
  settingsWidth,
  uiSpaceScale,
}: {
  zIndex: number;
  dockedBesideRunSettings: boolean;
  settingsWidth: number;
  uiSpaceScale?: number;
}): { zIndex: number; right: number } {
  return {
    zIndex,
    right: floatingMonitorRightInset({
      dockedBesideRunSettings,
      settingsWidth,
      uiSpaceScale,
    }),
  };
}

export const FLOATING_MONITOR_SCALE_MIN = 232 / FLOATING_MONITOR_WIDTH;
export const FLOATING_MONITOR_SCALE_MAX = 520 / FLOATING_MONITOR_WIDTH;

export function clampMonitorScale(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    return 1;
  }
  const scale = Math.round(value * 1000) / 1000;
  return Math.max(FLOATING_MONITOR_SCALE_MIN, Math.min(FLOATING_MONITOR_SCALE_MAX, scale));
}

export function cornerScale(startScale: number, startWidth: number, width: number): number {
  return startWidth > 0 ? clampMonitorScale((startScale * width) / startWidth) : startScale;
}
