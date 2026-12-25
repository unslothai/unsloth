// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The monitor docks left of the Run settings panel, or yields where there is no room. */

export const FLOATING_MONITOR_EDGE_INSET = 16;
/** Half the aside's resize handle sits outside it; it scales with --ui-space-scale (index.css). */
export const FLOATING_MONITOR_HANDLE_HALF_WIDTH = 4;

/** Non-finite or non-positive scales fall back to 1. */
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
  /** The panel's painted width, which leads the stored one during a drag. */
  settingsWidth: number;
  sidebarWidth: number;
  /** Viewport width; 0 or less means unknown, which skips the capacity check. */
  viewportWidth: number;
  monitorWidth?: number;
  uiSpaceScale?: number;
}

export interface FloatingMonitorLayout {
  visible: boolean;
  /** Hidden because the settings panel covers the corner; the caller keeps it mounted. */
  suppressed: boolean;
  dockedBesideRunSettings: boolean;
}

export function getFloatingMonitorLayout({
  isOpen,
  isMobile,
  isChatRoute,
  settingsPanelOpen,
  settingsWidth,
  sidebarWidth,
  viewportWidth,
  monitorWidth,
  uiSpaceScale,
}: FloatingMonitorDockState): FloatingMonitorLayout {
  // The store survives navigation, so a stale open flag on another route must not move the monitor.
  const runSettingsVisible = isChatRoute && settingsPanelOpen;
  // Docking needs room for sidebar, monitor and panel; at 768px there is not enough.
  const dockable =
    !isMobile &&
    dockedMonitorFits({
      viewportWidth,
      sidebarWidth,
      settingsWidth,
      monitorWidth,
      uiSpaceScale,
    });
  const suppressed = isOpen && runSettingsVisible && !dockable;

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
  // An unmeasured window keeps the dock rather than hiding the monitor on a guess.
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

/**
 * Caps a growing resize width so natural unclipped content height stays within
 * the available vertical space (`constraintsHeight - top`). Already-overflowing
 * panels cannot grow further, while inward drags can still shrink to `minWidth`.
 */
export function clampResizeWidthToHeight({
  candidateWidth,
  startWidth,
  naturalHeight,
  availableHeight,
  minWidth,
  maxWidth,
}: {
  candidateWidth: number;
  startWidth: number;
  naturalHeight: number;
  availableHeight: number;
  minWidth: number;
  maxWidth: number;
}): number {
  const upper = Math.max(minWidth, maxWidth);
  const clamped = Math.max(minWidth, Math.min(upper, candidateWidth));
  if (
    !(naturalHeight > 0 && availableHeight > 0) ||
    naturalHeight <= availableHeight ||
    clamped <= startWidth
  ) {
    return clamped;
  }
  const verticalFit = clamped * (availableHeight / naturalHeight);
  const capped = Math.max(startWidth, verticalFit);
  return Math.max(minWidth, Math.min(upper, Math.min(clamped, capped)));
}

/**
 * Computes the effective rendered scale for a preferred user scale inside the
 * current viewport bounds without mutating the preferred scale. Zero or
 * non-positive bounds (e.g. minimized Windows Desktop frames) preserve the
 * current scale.
 */
export function effectiveMonitorScale({
  preferredScale,
  currentScale,
  baseWidth,
  naturalHeight,
  constraintsWidth,
  constraintsHeight,
}: {
  preferredScale: number;
  currentScale: number;
  baseWidth: number;
  naturalHeight: number;
  constraintsWidth: number;
  constraintsHeight: number;
}): number {
  const preferred = clampMonitorScale(preferredScale);
  const activeScale =
    Number.isFinite(currentScale) && currentScale > 0
      ? clampMonitorScale(currentScale)
      : preferred;
  if (!(constraintsWidth > 0 && constraintsHeight > 0)) {
    return activeScale;
  }
  const widthCap =
    baseWidth > 0 && Number.isFinite(baseWidth)
      ? constraintsWidth / baseWidth
      : FLOATING_MONITOR_SCALE_MAX;
  const heightPerScale =
    naturalHeight > 0 && Number.isFinite(naturalHeight)
      ? naturalHeight / activeScale
      : 0;
  const heightCap =
    heightPerScale > 0
      ? constraintsHeight / heightPerScale
      : FLOATING_MONITOR_SCALE_MAX;
  return clampMonitorScale(
    Math.min(preferred, FLOATING_MONITOR_SCALE_MAX, widthCap, heightCap),
  );
}

const SCALE_SYNC_EPSILON = 0.005;
const VIEWPORT_SYNC_EPSILON_PX = 0.5;
const HEIGHT_DROP_EPSILON_PX = 2;

export interface MonitorScaleSyncState {
  constraintsWidth: number;
  constraintsHeight: number;
  shrinkCeiling: number | null;
  settledHeight: number | null;
  settledScale: number | null;
}

export function createMonitorScaleSyncState(): MonitorScaleSyncState {
  return {
    constraintsWidth: 0,
    constraintsHeight: 0,
    shrinkCeiling: null,
    settledHeight: null,
    settledScale: null,
  };
}

export function resetMonitorScaleSyncState(state: MonitorScaleSyncState): void {
  state.shrinkCeiling = null;
  state.settledHeight = null;
  state.settledScale = null;
}

/**
 * Advances passive viewport/content scale syncing with an epsilon-tolerant
 * oscillation guard. Blocks wrap -> shrink -> unwrap -> grow ping-pong cycles
 * (including float drift) while clearing the latch on viewport changes or
 * genuine intrinsic content height reductions at the settled scale.
 */
export function stepMonitorScaleSync(
  state: MonitorScaleSyncState,
  {
    preferredScale,
    currentScale,
    baseWidth,
    naturalHeight,
    constraintsWidth,
    constraintsHeight,
  }: {
    preferredScale: number;
    currentScale: number;
    baseWidth: number;
    naturalHeight: number;
    constraintsWidth: number;
    constraintsHeight: number;
  },
): number | null {
  if (!(constraintsWidth > 0 && constraintsHeight > 0)) {
    return null;
  }

  const viewportChanged =
    Math.abs(constraintsWidth - state.constraintsWidth) > VIEWPORT_SYNC_EPSILON_PX ||
    Math.abs(constraintsHeight - state.constraintsHeight) > VIEWPORT_SYNC_EPSILON_PX;
  if (viewportChanged) {
    state.constraintsWidth = constraintsWidth;
    state.constraintsHeight = constraintsHeight;
    resetMonitorScaleSyncState(state);
  }

  if (
    state.shrinkCeiling !== null &&
    Math.abs(currentScale - state.shrinkCeiling) <= SCALE_SYNC_EPSILON
  ) {
    if (state.settledHeight === null) {
      if (naturalHeight > 0 && Number.isFinite(naturalHeight)) {
        state.settledHeight = naturalHeight;
        state.settledScale = currentScale;
      }
    } else if (
      state.settledScale !== null &&
      Math.abs(currentScale - state.settledScale) <= SCALE_SYNC_EPSILON &&
      naturalHeight > 0 &&
      state.settledHeight - naturalHeight > HEIGHT_DROP_EPSILON_PX
    ) {
      resetMonitorScaleSyncState(state);
    }
  }

  const rawNext = effectiveMonitorScale({
    preferredScale,
    currentScale,
    baseWidth,
    naturalHeight,
    constraintsWidth,
    constraintsHeight,
  });
  const targetPreferred = clampMonitorScale(preferredScale);
  const next =
    state.shrinkCeiling !== null && rawNext > state.shrinkCeiling
      ? Math.min(rawNext, state.shrinkCeiling)
      : rawNext;

  const shouldShrink =
    next < currentScale &&
    (currentScale - next >= SCALE_SYNC_EPSILON ||
      naturalHeight > constraintsHeight + 1);
  const shouldGrow =
    next > currentScale &&
    (next === targetPreferred || next - currentScale >= SCALE_SYNC_EPSILON) &&
    (state.shrinkCeiling === null || next <= state.shrinkCeiling + SCALE_SYNC_EPSILON);

  if (shouldShrink) {
    state.shrinkCeiling = next;
    state.settledHeight = null;
    state.settledScale = null;
    return next;
  }
  if (shouldGrow) {
    return next;
  }
  return null;
}
