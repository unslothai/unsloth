// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DEFAULT_APP_WINDOW_SIZE_BOUNDS,
  type LogicalWindowSize,
  type WindowSizeBounds,
  calculateWindowSizeBounds,
} from "./window-layout.ts";

export type WindowLayoutGuard = () => boolean;

export async function prepareSetupWindow(options: {
  resetLayout: () => Promise<unknown>;
  unmaximize: () => Promise<void>;
  clearConstraints: () => Promise<void>;
  enableResize: () => Promise<void>;
  resizeForSetup: () => Promise<boolean>;
  disableResize: () => Promise<void>;
  isCurrent: WindowLayoutGuard;
}): Promise<boolean> {
  const {
    resetLayout,
    unmaximize,
    clearConstraints,
    enableResize,
    resizeForSetup,
    disableResize,
    isCurrent,
  } = options;
  await resetLayout();
  if (!isCurrent()) return false;
  await unmaximize();
  if (!isCurrent()) return false;
  await clearConstraints();
  if (!isCurrent()) return false;
  // GTK can ignore resizing a non-resizable restored window.
  await enableResize();
  if (!isCurrent()) return false;
  if (!(await resizeForSetup()) || !isCurrent()) return false;
  await disableResize();
  return isCurrent();
}

type WorkAreaMonitor = {
  scaleFactor: number;
  workArea: {
    size: {
      toLogical: (scaleFactor: number) => LogicalWindowSize;
    };
  };
};

type PhysicalWindowSize = {
  width: number;
  height: number;
};

export type MeasuredWindowLayout<Monitor extends WorkAreaMonitor> = {
  bounds: WindowSizeBounds;
  monitor: Monitor | null;
  frameSize: PhysicalWindowSize;
};

type WindowMonitorReader<Monitor extends WorkAreaMonitor> = {
  currentMonitor: () => Promise<Monitor | null>;
  primaryMonitor: () => Promise<Monitor | null>;
  innerSize?: () => Promise<PhysicalWindowSize>;
  outerSize?: () => Promise<PhysicalWindowSize>;
};

export async function measureWindowLayout<Monitor extends WorkAreaMonitor>(
  reader: WindowMonitorReader<Monitor>,
  isCurrent: WindowLayoutGuard,
  logicalPerCssPx: (monitorScale: number) => number = () => 1,
): Promise<MeasuredWindowLayout<Monitor> | null> {
  const monitor =
    (await reader.currentMonitor()) ?? (await reader.primaryMonitor());
  if (!isCurrent()) return null;

  const frameSize = { width: 0, height: 0 };
  let availableInnerSize: LogicalWindowSize | undefined;
  if (monitor) {
    availableInnerSize = monitor.workArea.size.toLogical(monitor.scaleFactor);
    if (reader.innerSize && reader.outerSize) {
      const [innerSize, outerSize] = await Promise.all([
        reader.innerSize(),
        reader.outerSize(),
      ]);
      if (!isCurrent()) return null;
      frameSize.width = Math.max(0, outerSize.width - innerSize.width);
      frameSize.height = Math.max(0, outerSize.height - innerSize.height);
      availableInnerSize = {
        width: Math.max(
          1,
          availableInnerSize.width - frameSize.width / monitor.scaleFactor,
        ),
        height: Math.max(
          1,
          availableInnerSize.height - frameSize.height / monitor.scaleFactor,
        ),
      };
    }
  }

  const bounds = availableInnerSize
    ? calculateWindowSizeBounds(
        availableInnerSize,
        monitor ? logicalPerCssPx(monitor.scaleFactor) : 1,
      )
    : DEFAULT_APP_WINDOW_SIZE_BOUNDS;
  return { bounds, monitor, frameSize };
}

export function shouldFinishWindowLayoutWait(
  sawNativeChange: boolean,
): boolean {
  return sawNativeChange;
}

type ResolutionQuery = {
  addEventListener: (type: "change", listener: () => void) => void;
  removeEventListener: (type: "change", listener: () => void) => void;
};

export type PixelRatioSource = {
  devicePixelRatio: () => number;
  matchResolution: (dppx: number) => ResolutionQuery | null;
};

export function observeDevicePixelRatio(
  source: PixelRatioSource,
  onChange: () => void,
): () => void {
  let query: ResolutionQuery | null = null;
  let disposed = false;
  const listen = () => {
    query?.removeEventListener("change", handle);
    query = disposed ? null : source.matchResolution(source.devicePixelRatio());
    query?.addEventListener("change", handle);
  };
  function handle() {
    listen();
    if (!disposed) onChange();
  }
  listen();
  return () => {
    disposed = true;
    query?.removeEventListener("change", handle);
    query = null;
  };
}
type FinalizeAppWindowLayoutOptions<Monitor extends WorkAreaMonitor> = {
  restored: boolean;
  nativeRestored?: boolean;
  measured: MeasuredWindowLayout<Monitor>;
  show: () => Promise<boolean>;
  waitForSettled?: () => Promise<void>;
  measure: () => Promise<MeasuredWindowLayout<Monitor> | null>;
  setMinimumConstraints: (minimum: LogicalWindowSize) => Promise<void>;
  enforceBounds: (bounds: WindowSizeBounds) => Promise<void>;
  keepOnScreen?: (measured: MeasuredWindowLayout<Monitor>) => Promise<void>;
  isCurrent: WindowLayoutGuard;
};

export async function finalizeAppWindowLayout<Monitor extends WorkAreaMonitor>({
  restored,
  nativeRestored = false,
  measured,
  show,
  waitForSettled,
  measure,
  setMinimumConstraints,
  enforceBounds,
  keepOnScreen,
  isCurrent,
}: FinalizeAppWindowLayoutOptions<Monitor>): Promise<void> {
  if (!isCurrent()) return;
  // restoreState returns before the native resize lands.
  if (restored && !nativeRestored) {
    await waitForSettled?.();
    if (!isCurrent()) return;
  }
  const shown = await show();
  if (!isCurrent()) return;
  // Hidden autostart can't find its monitor until shown.
  if (restored && !shown) return;
  if (restored) {
    if (nativeRestored) await waitForSettled?.();
    if (!isCurrent()) return;
    measured = (await measure()) ?? measured;
    if (!isCurrent()) return;
  }

  await setMinimumConstraints(measured.bounds.minimum);
  if (!isCurrent()) return;
  // A fallback monitor must not cap restored sizes.
  await enforceBounds(
    restored ? { minimum: measured.bounds.minimum } : measured.bounds,
  );
  if (!restored || !isCurrent()) return;
  await keepOnScreen?.(measured);
}

type MinimumSizeWindow = {
  isRestored: () => Promise<boolean>;
  onResized: (handler: () => void) => Promise<() => void>;
  applyFloor: (minimum: LogicalWindowSize) => Promise<void>;
};

export type MinimumSizeApplier = {
  apply: (minimum: LogicalWindowSize) => Promise<void>;
  cancel: () => void;
};

/** tao's size floor unmaximizes (#13616); wait out maximized, fullscreen, minimized. */
export function createMinimumSizeApplier(
  win: MinimumSizeWindow,
): MinimumSizeApplier {
  let pending: LogicalWindowSize | null = null;
  let listening: Promise<() => void> | null = null;

  const stopListening = () => {
    const unlisten = listening;
    listening = null;
    unlisten?.then((stop) => stop()).catch(() => undefined);
  };

  const flush = async () => {
    if (!pending || !(await win.isRestored()) || !pending) return;
    const minimum = pending;
    pending = null;
    stopListening();
    await win.applyFloor(minimum);
  };

  return {
    apply: async (minimum) => {
      pending = minimum;
      if (await win.isRestored()) {
        await flush();
        return;
      }
      listening ??= win.onResized(() => {
        flush().catch(() => undefined);
      });
      await listening;
      // A restore during listener setup sent no resize.
      await flush();
    },
    cancel: () => {
      pending = null;
      stopListening();
    },
  };
}
