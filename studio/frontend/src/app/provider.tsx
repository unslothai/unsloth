// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AppReadinessBoundary } from "@/components/app-readiness";
import { useImageViewerStore } from "@/components/image-viewer";
import { LlamaUpdateBanner } from "@/components/llama-update-banner";
import {
  ClosingScreen,
  StartupScreen,
} from "@/components/tauri/startup-screen";
import { UpdateBanner } from "@/components/tauri/update-banner";
import { UpdatePopup } from "@/components/tauri/update-popup";
import {
  WindowTitlebar,
  shouldUseCustomWindowTitlebar,
  shouldUseNativeMacWindowTitlebar,
} from "@/components/tauri/window-titlebar";
import { Toaster } from "@/components/ui/sonner";
import { TitleTooltipLayer } from "@/components/ui/title-tooltip";
import { TooltipProvider } from "@/components/ui/tooltip";
import { WebUpdateBanner } from "@/components/web/update-banner";
import {
  fetchDeviceType,
  forgetMeasuredVerdict,
  usePlatformStore,
} from "@/config/env";
import { routeLoadsTorch, routeNeedsHardware } from "@/config/hardware-verdict";
import { getTauriAuthFailure, tauriAutoAuth } from "@/features/auth";
import { resyncInferenceStatusAfterServerModelChange } from "@/features/chat/hooks/resync-inference-status-lazy";
import { DeepLinkHandler } from "@/features/deep-links";
import { receiveSharedRunConfigUrls } from "@/features/model-picker/sharing/receive-link";
import {
  DownloadManagerPanel,
  dismissStartToasts,
} from "@/features/hub/download-manager";
import { LoadedModelsIndicator } from "@/features/loaded-models";
import { FloatingStopReading } from "@/components/floating-stop-reading";
import {
  NATIVE_MAC_TITLEBAR_HEIGHT_VAR,
  NATIVE_MAC_TRAFFIC_LIGHT_INSET_VAR,
  getAppliedInterfaceZoom,
  subscribeAppliedInterfaceZoom,
} from "@/features/settings/lib/interface-scale-runtime";
import {
  applyCustomizationToDocument,
  useAppearanceCustomStore,
} from "@/features/settings/stores/appearance-custom-store";
import {
  applyInterfaceScale,
  useInterfaceScaleStore,
} from "@/features/settings/stores/interface-scale-store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { notifyRendererReady } from "@/features/settings/api/gpu-rendering";
import {
  syncBrowserThemeColor,
  usePalette,
  useTheme,
} from "@/features/settings/stores/theme-store";
import { SttDownloadPrompt } from "@/features/settings/components/stt-download-prompt";
import { TauriRepairContext } from "@/hooks/tauri-repair-context";
import {
  TauriUpdateContext,
  useDesktopUpdate,
} from "@/hooks/tauri-update-context";
import { type BackendStatus, useTauriBackend } from "@/hooks/use-tauri-backend";
import { useTauriUpdate } from "@/hooks/use-tauri-update";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { isTauri } from "@/lib/api-base";
import {
  getDesktopFullscreen,
  subscribeDesktopFullscreen,
} from "@/lib/desktop-fullscreen";
import { setDesktopUpdateCheck } from "@/lib/desktop-update-check";
import { followDesktopUpdateScreen } from "@/lib/desktop-update-activity";
import { installDismissClickStreakGuard } from "@/lib/dismiss-click-streak";
import { listenForSavedFiles } from "@/lib/saved-file-toast";
import { useDocumentFlag } from "@/lib/document-flag";
import { refreshWindowChromeTop } from "@/lib/window-chrome";
import {
  CHAT_SETTINGS_INSET_VAR,
  COMPOSER_CLEARANCE_VAR,
  cornerInsetScope,
  getToastOffsets,
  insetPastChatSettings,
} from "@/lib/toast-offset";
import { Z_LAYER } from "@/lib/z-layers";
import { useNavigate, useRouterState } from "@tanstack/react-router";
import { setDesktopShellReady, setUpdatePopupOpen } from "./desktop-shell-ready";
import {
  measureThinScrollbar,
  watchLowDeviceScale,
  watchThreadScrollbarGutter,
} from "./low-device-scale";
import { MotionConfig } from "motion/react";
import {
  type CSSProperties,
  type ReactNode,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { MODAL_SURFACE, useSurfaceRef } from "@/lib/surface-registry";
import {
  type LogicalWindowSize,
  PREFERRED_SETUP_WINDOW_SIZE,
  type WindowSizeBounds,
  calculateCenteredPosition,
  calculateFirstAppWindowSize,
  calculateOnScreenRect,
  constrainWindowSize,
  fitWindowSize,
} from "./window-layout";
import {
  type MeasuredWindowLayout,
  type MinimumSizeApplier,
  type PixelRatioSource,
  type WindowLayoutGuard,
  createMinimumSizeApplier,
  finalizeAppWindowLayout,
  measureWindowLayout,
  observeDevicePixelRatio,
  prepareSetupWindow,
  shouldFinishWindowLayoutWait,
} from "./window-layout-lifecycle";

interface AppProviderProps {
  children: ReactNode;
}

type TauriWindowMode = "setup" | "app";
type WindowModule = typeof import("@tauri-apps/api/window");
type TauriWindow = Awaited<ReturnType<WindowModule["getCurrentWindow"]>>;
type TauriMonitor = NonNullable<
  Awaited<ReturnType<WindowModule["currentMonitor"]>>
>;

// Keep in step with MOBILE_BREAKPOINT in hooks/use-mobile.ts.
const MIN_DESKTOP_LAYOUT_WIDTH = 768;

// Gutters keep the overflow clip from cutting card shadows (#9246), sized to the dark-mode shadow.
const STACK_SHADOW_GUTTER_BOTTOM = 16;
const STACK_SHADOW_GUTTER_TOP = 16;
const STACK_SHADOW_GUTTER_LEFT = 28;
const STACK_CARD_INSET_RIGHT = 16;
// Rail stays flush; only its padding grows past the open Run settings panel.
const STACK_CARD_INSET_RIGHT_PAST_PANEL = `calc(${STACK_CARD_INSET_RIGHT}px + var(${CHAT_SETTINGS_INSET_VAR}, 0px))`;
const STACK_SHADOW_GUTTER_BOTTOM_PAST_COMPOSER = `calc(${STACK_SHADOW_GUTTER_BOTTOM}px + var(${COMPOSER_CLEARANCE_VAR}, 0px))`;

function BlockingScreenFlag() {
  useDocumentFlag("data-blocking-screen-open", true);
  return null;
}

// macOS page zoom does not change dpr; Windows dpr already includes zoom.
function logicalPerCssPx(monitorScale: number): number {
  const zoom = Math.max(1, getAppliedInterfaceZoom());
  if (typeof window === "undefined" || !(monitorScale > 0)) return zoom;
  const ratio = window.devicePixelRatio / monitorScale;
  return Math.max(zoom, Number.isFinite(ratio) ? ratio : 1);
}

// Autostart passes --hidden: layout still applies, but the window stays in the tray.
let launchedHidden: Promise<boolean> | null = null;
function wasLaunchedHidden(): Promise<boolean> {
  launchedHidden ??= import("@tauri-apps/api/core")
    .then(({ invoke }) => invoke<boolean>("was_launched_hidden"))
    .catch(() => false);
  return launchedHidden;
}

type WindowLayoutObserver = {
  waitForSettled: () => Promise<void>;
  dispose: () => void;
};

const WINDOW_LAYOUT_POLL_MS = 50;
const WINDOW_LAYOUT_TIMEOUT_MS = 1000;

function delay(milliseconds: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

async function observeWindowLayout(
  win: TauriWindow,
  isCurrent: WindowLayoutGuard,
): Promise<WindowLayoutObserver | null> {
  let revision = 0;
  const noteChange = () => {
    revision += 1;
  };
  const unlistenResized = await win.onResized(noteChange);
  let unlistenMoved: (() => void) | undefined;
  try {
    unlistenMoved = await win.onMoved(noteChange);
  } catch (error) {
    unlistenResized();
    throw error;
  }
  if (!isCurrent()) {
    unlistenResized();
    unlistenMoved();
    return null;
  }

  return {
    waitForSettled: async () => {
      let observedRevision = 0;
      let sawNativeChange = revision > 0;
      for (
        let elapsed = 0;
        elapsed < WINDOW_LAYOUT_TIMEOUT_MS && isCurrent();
        elapsed += WINDOW_LAYOUT_POLL_MS
      ) {
        await delay(WINDOW_LAYOUT_POLL_MS);
        if (revision !== observedRevision) {
          observedRevision = revision;
          sawNativeChange = true;
          continue;
        }
        if (shouldFinishWindowLayoutWait(sawNativeChange)) {
          return;
        }
      }
    },
    dispose: () => {
      unlistenResized();
      unlistenMoved();
    },
  };
}

function measureTauriWindowLayout(
  windowModule: WindowModule,
  win: TauriWindow,
  isCurrent: WindowLayoutGuard,
): Promise<MeasuredWindowLayout<TauriMonitor> | null> {
  return measureWindowLayout(
    {
      currentMonitor: () => windowModule.currentMonitor(),
      primaryMonitor: () => windowModule.primaryMonitor(),
      innerSize: () => win.innerSize(),
      outerSize: () => win.outerSize(),
    },
    isCurrent,
    logicalPerCssPx,
  );
}

let minimumSizeApplier: MinimumSizeApplier | null = null;

function windowMinimumSize(win: TauriWindow): MinimumSizeApplier {
  minimumSizeApplier ??= createMinimumSizeApplier({
    isRestored: async () => {
      const [maximized, fullscreen, minimized] = await Promise.all([
        win.isMaximized(),
        win.isFullscreen(),
        win.isMinimized(),
      ]);
      return !maximized && !fullscreen && !minimized;
    },
    onResized: (handler) => win.onResized(handler),
    applyFloor: (minimum) =>
      win.setSizeConstraints({
        minWidth: minimum.width,
        minHeight: minimum.height,
      }),
  });
  return minimumSizeApplier;
}

async function placeWindow(
  win: TauriWindow,
  { LogicalSize, PhysicalPosition }: WindowModule,
  { monitor, frameSize }: MeasuredWindowLayout<TauriMonitor>,
  size: LogicalWindowSize,
  isCurrent: WindowLayoutGuard,
): Promise<void> {
  await win.setSize(new LogicalSize(size.width, size.height));
  if (!isCurrent()) return;
  if (!monitor) {
    await win.center();
    return;
  }
  // GTK may still report stale geometry, so center from the requested size.
  const scaleFactor = await win.scaleFactor();
  if (!isCurrent()) return;
  const position = calculateCenteredPosition(monitor.workArea, {
    width: Math.round(size.width * scaleFactor) + frameSize.width,
    height: Math.round(size.height * scaleFactor) + frameSize.height,
  });
  await win.setPosition(new PhysicalPosition(position.x, position.y));
}

async function keepWindowOnScreen(
  win: TauriWindow,
  { availableMonitors, PhysicalPosition, PhysicalSize }: WindowModule,
  { monitor }: MeasuredWindowLayout<TauriMonitor>,
  isCurrent: WindowLayoutGuard,
): Promise<void> {
  if (!monitor) return;
  const [maximized, fullscreen, minimized] = await Promise.all([
    win.isMaximized(),
    win.isFullscreen(),
    win.isMinimized(),
  ]);
  if (!isCurrent() || maximized || fullscreen || minimized) return;

  const [position, outerSize, innerSize, monitors] = await Promise.all([
    win.outerPosition(),
    win.outerSize(),
    win.innerSize(),
    availableMonitors(),
  ]);
  if (!isCurrent()) return;
  const screens = monitors.length > 0 ? monitors : [monitor];
  const next = calculateOnScreenRect(
    { position, size: outerSize },
    screens.map((screen) => ({ position: screen.position, size: screen.size })),
    monitor.workArea,
    monitor.scaleFactor,
  );
  if (!next) return;

  // Tauri sizes the inner rectangle but positions the outer one.
  if (
    next.size.width !== outerSize.width ||
    next.size.height !== outerSize.height
  ) {
    await win.setSize(
      new PhysicalSize(
        Math.max(1, innerSize.width - (outerSize.width - next.size.width)),
        Math.max(1, innerSize.height - (outerSize.height - next.size.height)),
      ),
    );
    if (!isCurrent()) return;
  }
  await win.setPosition(new PhysicalPosition(next.position.x, next.position.y));
}

function windowPixelRatioSource(): PixelRatioSource | null {
  if (
    typeof window === "undefined" ||
    typeof window.matchMedia !== "function"
  ) {
    return null;
  }
  return {
    devicePixelRatio: () => window.devicePixelRatio,
    matchResolution: (dppx) => window.matchMedia(`(resolution: ${dppx}dppx)`),
  };
}

async function reapplyWindowSizeConstraints(
  isCurrent: WindowLayoutGuard,
): Promise<void> {
  const windowModule = await import("@tauri-apps/api/window");
  if (!isCurrent()) return;

  const win = windowModule.getCurrentWindow();
  const measured = await measureTauriWindowLayout(windowModule, win, isCurrent);
  if (!measured || !isCurrent()) return;

  const { minimum } = measured.bounds;
  await windowMinimumSize(win).apply(minimum);
  if (!isCurrent()) return;
  // No maximum: capping here would fight a user's own larger size.
  await enforceWindowSizeBounds(win, windowModule.LogicalSize, isCurrent, {
    minimum,
  });
}

async function showSetupWindow(isCurrent: WindowLayoutGuard): Promise<void> {
  const windowModule = await import("@tauri-apps/api/window");
  const { invoke } = await import("@tauri-apps/api/core");
  if (!isCurrent()) return;

  const win = windowModule.getCurrentWindow();
  if (
    !(await prepareSetupWindow({
      resetLayout: () => invoke("reset_app_window_layout_initialized"),
      unmaximize: () => win.unmaximize(),
      clearConstraints: () => {
        windowMinimumSize(win).cancel();
        return win.setSizeConstraints(null);
      },
      enableResize: () => win.setResizable(true),
      resizeForSetup: async () => {
        const measured = await measureTauriWindowLayout(
          windowModule,
          win,
          isCurrent,
        );
        if (!measured) return false;
        const setupSize = fitWindowSize(
          PREFERRED_SETUP_WINDOW_SIZE,
          measured.bounds.maximum,
        );
        await placeWindow(win, windowModule, measured, setupSize, isCurrent);
        return isCurrent();
      },
      disableResize: () => win.setResizable(false),
      isCurrent,
    }))
  ) {
    return;
  }
  if (await wasLaunchedHidden()) return;
  if (!isCurrent()) return;
  await win.show();
  void notifyRendererReady();
}

async function enforceWindowSizeBounds(
  win: TauriWindow,
  LogicalSize: WindowModule["LogicalSize"],
  isCurrent: WindowLayoutGuard,
  bounds: WindowSizeBounds,
  requestedSize: LogicalWindowSize = bounds.minimum,
): Promise<void> {
  const [innerSize, scaleFactor, isMaximized, isFullscreen] = await Promise.all(
    [win.innerSize(), win.scaleFactor(), win.isMaximized(), win.isFullscreen()],
  );
  if (!isCurrent()) return;
  if (isMaximized || isFullscreen) return;

  const currentSize = {
    width: Math.round(innerSize.width / scaleFactor),
    height: Math.round(innerSize.height / scaleFactor),
  };
  // Linux can briefly report the pre-resize size from its GTK cache.
  const nextSize = constrainWindowSize(currentSize, requestedSize, bounds);
  if (
    nextSize.width !== currentSize.width ||
    nextSize.height !== currentSize.height
  ) {
    await win.setSize(new LogicalSize(nextSize.width, nextSize.height));
  }
}

async function applyAppWindowLayout(
  isCurrent: WindowLayoutGuard,
): Promise<void> {
  const windowModule = await import("@tauri-apps/api/window");
  const { invoke } = await import("@tauri-apps/api/core");
  const { restoreStateCurrent, StateFlags } = await import(
    "@tauri-apps/plugin-window-state"
  );
  if (!isCurrent()) return;

  const win = windowModule.getCurrentWindow();
  // Setup can create plugin state, so app layout init has its own marker.
  const [hasInitializedAppLayout, hasSavedState] = await Promise.all([
    invoke<boolean>("has_initialized_app_window_layout"),
    invoke<boolean>("has_saved_window_state"),
  ]);
  if (!isCurrent()) return;

  await win.setResizable(true);
  if (!isCurrent()) return;
  const measured = await measureTauriWindowLayout(windowModule, win, isCurrent);
  if (!measured) return;

  let requestedSize: LogicalWindowSize | undefined;
  let restored = false;
  let nativeRestored = false;
  let layoutObserver: WindowLayoutObserver | null = null;
  try {
    if (hasInitializedAppLayout && hasSavedState) {
      restored = true;
      nativeRestored = await invoke<boolean>("take_native_layout_restored");
      if (!isCurrent()) return;
      // Subscribe before restoring so native events cannot race listener setup.
      layoutObserver = await observeWindowLayout(win, isCurrent);
      if (!layoutObserver) return;
      if (!nativeRestored) {
        await restoreStateCurrent(
          StateFlags.SIZE | StateFlags.POSITION | StateFlags.MAXIMIZED,
        );
        if (!isCurrent()) return;
      }
    } else {
      const cssSafeLogicalWidth = measured.monitor
        ? Math.round(
            MIN_DESKTOP_LAYOUT_WIDTH *
              logicalPerCssPx(measured.monitor.scaleFactor),
          )
        : undefined;
      requestedSize = calculateFirstAppWindowSize(
        measured.bounds,
        cssSafeLogicalWidth,
      );
      await placeWindow(win, windowModule, measured, requestedSize, isCurrent);
    }
    const hiddenAtLaunch = await wasLaunchedHidden();
    if (!isCurrent()) return;
    await finalizeAppWindowLayout({
      restored,
      nativeRestored,
      measured,
      show: async () => {
        if (hiddenAtLaunch) return false;
        if (!isCurrent()) return false;
        await win.show();
        void notifyRendererReady();
        return true;
      },
      waitForSettled: hiddenAtLaunch
        ? undefined
        : layoutObserver?.waitForSettled,
      measure: () => measureTauriWindowLayout(windowModule, win, isCurrent),
      setMinimumConstraints: (minimum) => windowMinimumSize(win).apply(minimum),
      enforceBounds: (bounds) =>
        enforceWindowSizeBounds(
          win,
          windowModule.LogicalSize,
          isCurrent,
          bounds,
          requestedSize,
        ),
      keepOnScreen: (current) =>
        keepWindowOnScreen(win, windowModule, current, isCurrent),
      isCurrent,
    });

    if (!isCurrent()) return;
    await invoke("mark_app_window_layout_initialized");
  } finally {
    layoutObserver?.dispose();
  }
}

async function showWindowFallback(): Promise<void> {
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  const win = getCurrentWindow();
  await win.setResizable(true);
  if (await wasLaunchedHidden()) return;
  await win.show();
  void notifyRendererReady();
}

function getTauriWindowMode(
  status: BackendStatus,
  hasEnteredAppMode: boolean,
): TauriWindowMode | null {
  switch (status) {
    case "checking":
      return null;
    case "not-installed":
    case "installing":
    case "install-error":
    case "needs-elevation":
    case "repairing":
    case "repair-error":
      return "setup";
    case "starting":
    case "running":
    case "stopped":
      return "app";
    case "error":
      return hasEnteredAppMode ? "app" : "setup";
  }
}

function TauriUpdateLayer({
  externalServerPort,
  stopAttachedServerAndUpdate,
  takeUpdateIntent,
  children,
  appContent,
}: {
  externalServerPort: number | null;
  stopAttachedServerAndUpdate: () => Promise<void>;
  takeUpdateIntent: () => boolean;
  children?: ReactNode;
  appContent: ReactNode;
}) {
  const hookUpdate = useTauriUpdate(externalServerPort);
  const takesOver =
    externalServerPort !== null &&
    hookUpdate.updatePolicyMode !== "manual_linux_package";
  const update = useDesktopUpdate({
    ...hookUpdate,
    installUpdate: takesOver
      ? stopAttachedServerAndUpdate
      : hookUpdate.installUpdate,
  });
  // On our own server, the first settled check resumes or drops the requested update.
  const { hasChecked, status: updateStatus, installUpdate } = hookUpdate;
  useEffect(() => {
    if (externalServerPort !== null || !hasChecked || updateStatus === "checking") {
      return;
    }
    if (takeUpdateIntent() && updateStatus === "available") {
      installUpdate().catch(console.error);
    }
  }, [externalServerPort, hasChecked, updateStatus, installUpdate, takeUpdateIntent]);
  const isUpdating =
    update.updating || (update.status === "error" && !update.dismissed);

  const checkForUpdateRef = useRef(update.checkForUpdate);
  checkForUpdateRef.current = update.checkForUpdate;
  useEffect(() => setDesktopUpdateCheck(() => void checkForUpdateRef.current()), []);

  const wasUpdatingRef = useRef(false);
  useEffect(() => {
    const wasUpdating = wasUpdatingRef.current;
    wasUpdatingRef.current = isUpdating;
    return followDesktopUpdateScreen(
      isUpdating,
      wasUpdating,
      resyncInferenceStatusAfterServerModelChange,
    );
  }, [isUpdating]);

  useLayoutEffect(() => {
    if (!isUpdating) return;
    setUpdatePopupOpen(true);
    useSettingsDialogStore.getState().closeDialog();
    useImageViewerStore.getState().close();
    return () => setUpdatePopupOpen(false);
  }, [isUpdating]);

  const content = isUpdating ? (
    <UpdatePopup
      status={update.status}
      logs={update.logs}
      backendProgress={update.backendProgress}
      progress={update.progress}
      withEngines={update.withEngines}
      error={update.error}
      onRetry={update.retryUpdate}
      onSkipRestart={update.skipAndRestart}
      onCopyDiagnostics={update.copyDiagnostics}
    />
  ) : (
    <div
      ref={cornerInsetScope}
      // Scrolls at the cap rather than spilling cards off screen; the gutter keeps the card shadows out of that clip.
      className="pointer-events-none modal-pe-live fixed bottom-0 right-0 flex max-h-[calc(100dvh-var(--studio-window-chrome-top,0px))] flex-col items-end gap-2 overflow-y-auto overflow-x-hidden overscroll-contain"
      data-testid="overlay-rail"
      data-overlay-rail=""
      // Its cards stay clickable over a macOS browser page (native-view.ts).
      data-native-rail=""
      // Gutters in px: rem spacing utilities would drift the cards off the corner.
      style={{
        paddingTop: STACK_SHADOW_GUTTER_TOP,
        paddingBottom: STACK_SHADOW_GUTTER_BOTTOM_PAST_COMPOSER,
        paddingLeft: STACK_SHADOW_GUTTER_LEFT,
        paddingRight: STACK_CARD_INSET_RIGHT_PAST_PANEL,
        zIndex: Z_LAYER.OVERLAY_STACK,
      }}
    >
      <UpdateBanner
        open={update.cardOpen}
        info={update.info}
        dismissed={update.dismissed}
        lastFailure={update.lastFailure}
        externalServerPort={externalServerPort}
        updatePolicyMode={update.updatePolicyMode}
        manualReleaseUrl={update.manualReleaseUrl}
        releasePageUrl={update.releasePageUrl}
        positioned={false}
        onInstall={update.installUpdate}
        onDismiss={update.dismiss}
        onCopyDiagnostics={update.copyDiagnostics}
      />
      {children}
    </div>
  );

  return (
    <TauriUpdateContext.Provider value={update}>
      {content}
      {appContent}
    </TauriUpdateContext.Provider>
  );
}

const HIDDEN_TITLEBAR_SIDEBAR_ROUTES = new Set([
  "/login",
  "/change-password",
  "/signup",
]);

const WEB_UPDATE_HIDDEN_ROUTES = new Set([
  "/login",
  "/change-password",
  "/signup",
]);

const MAC_NATIVE_CHROME_STYLE = {
  "--studio-titlebar-height": "0px",
  "--studio-mac-titlebar-height": NATIVE_MAC_TITLEBAR_HEIGHT_VAR,
  // macOS draws over the top pixel.
  "--studio-window-edge": "1px",
  "--studio-desktop-titlebar-height": NATIVE_MAC_TITLEBAR_HEIGHT_VAR,
  "--studio-titlebar-navigation-margin-top": "4px",
  "--studio-titlebar-navigation-offset-y": "2px",
  "--studio-mac-traffic-light-inset": NATIVE_MAC_TRAFFIC_LIGHT_INSET_VAR,
  "--studio-collapsed-chat-controls-inset": `calc(108px + ${NATIVE_MAC_TRAFFIC_LIGHT_INSET_VAR})`,
  "--studio-startup-top-inset": `calc(24px + ${NATIVE_MAC_TITLEBAR_HEIGHT_VAR})`,
  "--studio-content-top-inset": "0px",
  "--studio-non-chat-content-top-inset": NATIVE_MAC_TITLEBAR_HEIGHT_VAR,
  "--studio-hidden-route-top-inset": NATIVE_MAC_TITLEBAR_HEIGHT_VAR,
  // Chat chrome follows the UI font size; window geometry does not.
  "--studio-chat-header-height": "calc(44px * var(--ui-space-scale, 1))",
  "--studio-chat-header-padding-top": "calc(7px * var(--ui-space-scale, 1))",
  "--studio-media-header-left-inset": "calc(0.5rem * var(--ui-space-scale, 1))",
  "--studio-chat-control-height": "calc(30px * var(--ui-space-scale, 1))",
  "--studio-chat-header-right-inset": "0px",
} as CSSProperties;

const CUSTOM_CHROME_STYLE = {
  "--studio-titlebar-height": "0px",
  "--studio-custom-titlebar-height": "36px",
  "--studio-desktop-titlebar-height": "36px",
  "--studio-sidebar-expanded-width": "17.5rem",
  "--studio-sidebar-collapsed-width": "3rem",
  "--studio-collapsed-chat-controls-inset": "12px",
  // Lines New chat up with the title bar's sidebar button; text headers keep the inset above.
  "--studio-collapsed-new-chat-inset": "4px",
  "--studio-startup-top-inset": "44px",
  "--studio-content-top-inset": "36px",
  "--studio-non-chat-content-top-inset": "36px",
  "--studio-non-chat-scroller-top": "36px",
  "--studio-chat-scroller-top": "36px",
  "--studio-hidden-route-top-inset": "36px",
  "--studio-chat-header-height": "calc(46px * var(--ui-space-scale, 1))",
  "--studio-chat-header-padding-top": "calc(8px * var(--ui-space-scale, 1))",
  "--studio-media-header-left-inset": "calc(0.5rem * var(--ui-space-scale, 1))",
  "--studio-chat-control-height": "calc(30px * var(--ui-space-scale, 1))",
  "--studio-chat-header-left-inset": "calc(4px * var(--ui-space-scale, 1))",
  "--studio-browser-tab-height": "calc(28px * var(--ui-space-scale, 1))",
  "--studio-chat-header-right-inset": "0px",
  "--studio-window-control-inset": "138px",
} as CSSProperties;

const CUSTOM_CHROME_FULLSCREEN_STYLE = {
  ...CUSTOM_CHROME_STYLE,
  "--studio-custom-titlebar-height": "0px",
  "--studio-desktop-titlebar-height": "0px",
  "--studio-startup-top-inset": "8px",
  "--studio-content-top-inset": "0px",
  "--studio-non-chat-content-top-inset": "0px",
  "--studio-non-chat-scroller-top": "0px",
  "--studio-chat-scroller-top": "0px",
  "--studio-hidden-route-top-inset": "0px",
  "--studio-window-control-inset": "0px",
} as CSSProperties;

// Mirrored on <html> for overlays portalled into document.body.
function DesktopChromeVarsEffect({
  usesCustomTitlebar,
  usesNativeMacTitlebar,
  customTitlebarHidden,
}: {
  usesCustomTitlebar: boolean;
  usesNativeMacTitlebar: boolean;
  customTitlebarHidden: boolean;
}) {
  useEffect(() => {
    const el = document.documentElement;
    const set = (name: string, value: string | null) =>
      value === null
        ? el.style.removeProperty(name)
        : el.style.setProperty(name, value);
    const customTop = customTitlebarHidden ? "0px" : "36px";
    set("--studio-custom-titlebar-height", usesCustomTitlebar ? customTop : null);
    set(
      "--studio-mac-titlebar-height",
      usesNativeMacTitlebar ? NATIVE_MAC_TITLEBAR_HEIGHT_VAR : null,
    );
    set(
      "--studio-window-control-inset",
      usesCustomTitlebar ? (customTitlebarHidden ? "0px" : "138px") : null,
    );
    set("--studio-content-top-inset", usesCustomTitlebar ? customTop : null);
    set(
      "--studio-window-chrome-top",
      usesCustomTitlebar
        ? customTop
        : usesNativeMacTitlebar
          ? NATIVE_MAC_TITLEBAR_HEIGHT_VAR
          : null,
    );
    refreshWindowChromeTop();
    const stopZoom = usesNativeMacTitlebar
      ? subscribeAppliedInterfaceZoom(refreshWindowChromeTop)
      : null;
    return () => {
      stopZoom?.();
      set("--studio-custom-titlebar-height", null);
      set("--studio-mac-titlebar-height", null);
      set("--studio-window-control-inset", null);
      set("--studio-content-top-inset", null);
      set("--studio-window-chrome-top", null);
      refreshWindowChromeTop();
    };
  }, [usesCustomTitlebar, usesNativeMacTitlebar, customTitlebarHidden]);
  return null;
}

function TauriWrapper({ children }: { children: ReactNode }) {
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  const blockingScreenRef = useSurfaceRef<HTMLDivElement>(MODAL_SURFACE);
  const [desktopAuthReady, setDesktopAuthReady] = useState(!isTauri);
  const [appShellReady, setAppShellReady] = useState(false);
  const {
    status,
    logs,
    error,
    installDiskFull,
    isExternalServer,
    externalServerPort,
    currentStepIndex,
    progressDetail,
    startupMessage,
    elevationPackages,
    closing,
    startInstall,
    retry,
    keepCurrentInstall,
    retryInstall,
    approveElevation,
    copyDiagnostics,
    startRepair,
    stopAttachedServerAndUpdate,
    takeUpdateIntent,
  } = useTauriBackend(desktopAuthReady && appShellReady);

  // Manual repair reruns the installer to rebuild a CPU-only venv; a ref since startRepair churns.
  const startRepairRef = useRef(startRepair);
  startRepairRef.current = startRepair;
  const [upgradingToFull, setUpgradingToFull] = useState(false);
  const openAfterUpgradeRef = useRef<string | null>(null);
  const repairController = useMemo(
    () => ({
      repairInstall: () => {
        openAfterUpgradeRef.current = null;
        setUpgradingToFull(false);
        return startRepairRef.current({ forceInstaller: true });
      },
      upgradeToFull: (openAfter?: string) => {
        openAfterUpgradeRef.current = openAfter ?? null;
        setUpgradingToFull(true);
        return startRepairRef.current({ forceInstaller: true, fullInstall: true });
      },
      isExternalServer,
    }),
    [isExternalServer],
  );
  if (upgradingToFull && status === "running") setUpgradingToFull(false);

  const appliedWindowModeRef = useRef<TauriWindowMode | null>(null);
  const hasEnteredAppModeRef = useRef(false);
  const windowLayoutGenerationRef = useRef(0);
  const [desktopAuthRetry, setDesktopAuthRetry] = useState(0);
  const [nativeMacControlsHidden, setNativeMacControlsHidden] = useState(false);
  const canMountApp = status === "running" && desktopAuthReady;
  const navigate = useNavigate();
  useEffect(() => {
    const openAfter = openAfterUpgradeRef.current;
    if (!canMountApp || !openAfter) return;
    openAfterUpgradeRef.current = null;
    void navigate({ to: openAfter });
  }, [canMountApp, navigate]);
  useEffect(() => {
    if (!isTauri) return;
    setDesktopShellReady(canMountApp && appShellReady);
    return () => setDesktopShellReady(false);
  }, [canMountApp, appShellReady]);

  useEffect(() => {
    if (!isTauri) return;
    if (!canMountApp) {
      setAppShellReady(false);
      return;
    }
    if (appShellReady) return;
    // A failed chunk must not strand the user behind the splash; never bypass credential auth.
    const timeout = window.setTimeout(() => setAppShellReady(true), 15_000);
    return () => window.clearTimeout(timeout);
  }, [canMountApp, appShellReady]);

  const [windowRevealRevision, setWindowRevealRevision] = useState(0);
  const usesCustomTitlebar = shouldUseCustomWindowTitlebar();
  const usesNativeMacTitlebar = shouldUseNativeMacWindowTitlebar();
  const windowFullscreen = useSyncExternalStore(
    subscribeDesktopFullscreen,
    getDesktopFullscreen,
    () => false,
  );
  const customTitlebarHidden = usesCustomTitlebar && windowFullscreen;
  const hidesTitlebarSidebar = HIDDEN_TITLEBAR_SIDEBAR_ROUTES.has(pathname);

  useEffect(() => {
    if (!isTauri) return;
    return () => {
      windowLayoutGenerationRef.current += 1;
      appliedWindowModeRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!isTauri) return;
    let disposed = false;
    let stopListening: (() => void) | undefined;

    void wasLaunchedHidden().then(async (hiddenAtLaunch) => {
      if (!hiddenAtLaunch || disposed) return;
      const { getCurrentWindow } = await import("@tauri-apps/api/window");
      const unlisten = await getCurrentWindow().onFocusChanged(
        ({ payload }) => {
          if (!payload || disposed) return;
          stopListening?.();
          stopListening = undefined;
          launchedHidden = Promise.resolve(false);
          appliedWindowModeRef.current = null;
          setWindowRevealRevision((revision) => revision + 1);
        },
      );
      if (disposed) unlisten();
      else stopListening = unlisten;
    });

    return () => {
      disposed = true;
      stopListening?.();
    };
  }, []);

  useEffect(() => {
    if (!isTauri) return;

    const nextMode = getTauriWindowMode(status, hasEnteredAppModeRef.current);
    if (!nextMode) {
      appliedWindowModeRef.current = null;
      windowLayoutGenerationRef.current += 1;
      return;
    }
    if (appliedWindowModeRef.current === nextMode) return;

    appliedWindowModeRef.current = nextMode;
    if (nextMode === "app") hasEnteredAppModeRef.current = true;

    const layoutGeneration = windowLayoutGenerationRef.current + 1;
    windowLayoutGenerationRef.current = layoutGeneration;
    const isCurrent = () =>
      windowLayoutGenerationRef.current === layoutGeneration;
    const applyWindowMode =
      nextMode === "setup" ? showSetupWindow : applyAppWindowLayout;
    applyWindowMode(isCurrent).catch(async () => {
      if (!isCurrent()) return;
      try {
        await showWindowFallback();
      } catch {
        /* swallow; window may still be functional */
      }
    });
  }, [status, windowRevealRevision]);

  // Mounted once: the layout effect returns early on mode-preserving changes and would drop it.
  useEffect(() => {
    if (!isTauri) return;
    const ratioSource = windowPixelRatioSource();
    if (!ratioSource) return;

    let disposed = false;
    const refresh = () => {
      if (disposed || appliedWindowModeRef.current !== "app") return;
      // Read on change: a newer layout pass owns the constraints and this one stands down.
      const generation = windowLayoutGenerationRef.current;
      reapplyWindowSizeConstraints(
        () => !disposed && windowLayoutGenerationRef.current === generation,
      ).catch(() => {
        /* swallow; the floor in force stands */
      });
    };
    const stop = observeDevicePixelRatio(ratioSource, refresh);
    const stopZoom = subscribeAppliedInterfaceZoom(refresh);
    return () => {
      disposed = true;
      stop();
      stopZoom();
    };
  }, []);

  useEffect(() => {
    if (!isTauri) {
      setDesktopAuthReady(true);
      return;
    }
    if (status !== "running") {
      setDesktopAuthReady(false);
      setDesktopAuthRetry(0);
      return;
    }

    let disposed = false;
    setDesktopAuthReady(false);
    tauriAutoAuth({ force: true }).then((authenticated) => {
      if (disposed) return;
      if (authenticated) {
        setDesktopAuthReady(true);
        return;
      }
      if (!getTauriAuthFailure()) {
        window.setTimeout(() => {
          if (!disposed) setDesktopAuthRetry((value) => value + 1);
        }, 500);
      }
    });

    return () => {
      disposed = true;
    };
  }, [status, desktopAuthRetry]);

  const servedRef = useRef(false);
  const verdictStaleRef = useRef(false);
  // A ref, so navigation does not trigger another health read.
  const pathnameRef = useRef(pathname);
  pathnameRef.current = pathname;
  useEffect(() => {
    if (status === "running") servedRef.current = true;
    else if (servedRef.current) verdictStaleRef.current = true;
  }, [status]);

  useEffect(() => {
    if (!isTauri || status !== "running" || !desktopAuthReady) return;
    if (verdictStaleRef.current) {
      verdictStaleRef.current = false;
      forgetMeasuredVerdict();
    }
    void fetchDeviceType({
      force: true,
      // The open page's beforeLoad will not rerun, so it asks for detection here.
      detectHardware: routeNeedsHardware(pathnameRef.current),
      confirmTorch: true,
      loadTorch: routeLoadsTorch(pathnameRef.current),
    }).catch(() => undefined);
  }, [status, desktopAuthReady]);

  useEffect(() => {
    if (!usesNativeMacTitlebar) return;
    let active = true;
    const refresh = () => {
      void import("@tauri-apps/api/window")
        .then(({ getCurrentWindow }) => getCurrentWindow().isFullscreen())
        .then((fullscreen) => {
          if (active) setNativeMacControlsHidden(fullscreen);
        })
        .catch(() => undefined);
    };
    const handleResize = () => {
      refresh();
    };
    refresh();
    window.addEventListener("resize", handleResize);

    return () => {
      active = false;
      window.removeEventListener("resize", handleResize);
    };
  }, [usesNativeMacTitlebar]);

  if (!isTauri) {
    return (
      <>
        {children}
        <div
          ref={cornerInsetScope}
          // Scrolls at the cap rather than spilling cards off screen; the gutter keeps the card shadows out of that clip.
          className="pointer-events-none modal-pe-live fixed bottom-0 right-0 flex max-h-[100dvh] flex-col items-end gap-2 overflow-y-auto overflow-x-hidden overscroll-contain"
          data-testid="overlay-rail"
          data-overlay-rail=""
          style={{
            paddingTop: STACK_SHADOW_GUTTER_TOP,
            paddingBottom: STACK_SHADOW_GUTTER_BOTTOM_PAST_COMPOSER,
            paddingLeft: STACK_SHADOW_GUTTER_LEFT,
            paddingRight: STACK_CARD_INSET_RIGHT_PAST_PANEL,
            zIndex: Z_LAYER.OVERLAY_STACK,
          }}
        >
          <WebUpdateBanner
            positioned={false}
            enabled={!WEB_UPDATE_HIDDEN_ROUTES.has(pathname)}
          />
          <LlamaUpdateBanner
            positioned={false}
            enabled={!WEB_UPDATE_HIDDEN_ROUTES.has(pathname)}
          />
          <DownloadManagerPanel positioned={false} />
          <FloatingStopReading />
          <LoadedModelsIndicator positioned={false} />
        </div>
      </>
    );
  }

  const showApp = canMountApp && appShellReady;
  const startupStatus = status === "running" ? "starting" : status;
  const startupProgressDetail = progressDetail;

  const shell = (
    <>
      {canMountApp && (
        <div
          className="h-full min-h-0"
          style={{ visibility: showApp ? "visible" : "hidden" }}
          inert={!showApp}
          aria-hidden={!showApp}
        >
          <AppReadinessBoundary onReady={setAppShellReady} revealed={showApp}>
            <TauriUpdateLayer
              externalServerPort={externalServerPort}
              stopAttachedServerAndUpdate={stopAttachedServerAndUpdate}
              takeUpdateIntent={takeUpdateIntent}
              appContent={children}
            >
              <LlamaUpdateBanner
                positioned={false}
                enabled={!hidesTitlebarSidebar}
              />
              <DownloadManagerPanel positioned={false} />
              <FloatingStopReading />
              <LoadedModelsIndicator positioned={false} />
            </TauriUpdateLayer>
          </AppReadinessBoundary>
        </div>
      )}
      {!showApp && (
        <div
          ref={blockingScreenRef}
          data-blocking-screen=""
          className="fixed inset-0 z-40 bg-background"
        >
          <BlockingScreenFlag />
          <StartupScreen
            status={startupStatus}
            logs={logs}
            error={error}
            diskFull={installDiskFull}
            currentStepIndex={currentStepIndex}
            progressDetail={startupProgressDetail}
            startupMessage={startupMessage}
            elevationPackages={elevationPackages}
            upgradingToFull={upgradingToFull}
            onInstall={startInstall}
            onRetry={retry}
            onKeepCurrent={() => {
              openAfterUpgradeRef.current = null;
              setUpgradingToFull(false);
              keepCurrentInstall();
            }}
            onRetryInstall={retryInstall}
            onApproveElevation={approveElevation}
            onStartServer={retry}
            onCopyDiagnostics={copyDiagnostics}
          />
        </div>
      )}
    </>
  );

  // Over the shell, not instead of it: a declined quit must not remount the tree.
  const content = (
    <TauriRepairContext.Provider value={repairController}>
      {shell}
      {closing && <ClosingScreen />}
    </TauriRepairContext.Provider>
  );

  const chromeVars = (
    <DesktopChromeVarsEffect
      usesCustomTitlebar={usesCustomTitlebar}
      usesNativeMacTitlebar={usesNativeMacTitlebar}
      customTitlebarHidden={customTitlebarHidden}
    />
  );

  if (!usesCustomTitlebar) {
    // macOS returns here before the custom-titlebar branch, so mount the updater banner too.
    if (usesNativeMacTitlebar) {
      return (
        <div
          className={
            hidesTitlebarSidebar
              ? "relative h-dvh min-h-0 overflow-x-hidden overflow-y-auto bg-background"
              : "relative h-dvh min-h-0 overflow-hidden bg-background"
          }
          style={
            nativeMacControlsHidden
              ? ({
                  ...MAC_NATIVE_CHROME_STYLE,
                  "--studio-mac-traffic-light-inset": "6px",
                  "--studio-window-edge": "0px",
                } as CSSProperties)
              : MAC_NATIVE_CHROME_STYLE
          }
        >
          {!showApp || hidesTitlebarSidebar ? (
            <div
              data-tauri-drag-region={true}
              aria-hidden="true"
              className="pointer-events-auto modal-pe-live fixed inset-x-0 top-0 z-50 h-[var(--studio-mac-titlebar-height,34px)] select-none"
            />
          ) : null}
          {chromeVars}
          {content}
        </div>
      );
    }

    return (
      <>
        {chromeVars}
        {content}
      </>
    );
  }

  const showSidebarSurface = showApp && !hidesTitlebarSidebar;

  return (
    <div
      className="relative h-dvh min-h-0 overflow-hidden bg-background"
      style={
        customTitlebarHidden ? CUSTOM_CHROME_FULLSCREEN_STYLE : CUSTOM_CHROME_STYLE
      }
    >
      {chromeVars}
      <WindowTitlebar
        showSidebarSurface={showSidebarSurface}
        fullscreen={customTitlebarHidden}
      />
      <div
        className={
          hidesTitlebarSidebar
            ? "h-full min-h-0 overflow-x-hidden overflow-y-auto"
            : "h-full min-h-0 overflow-hidden"
        }
      >
        {content}
      </div>
    </div>
  );
}

function AppearanceCustomizationEffect() {
  const { theme, resolved } = useTheme();
  const { palette } = usePalette();
  const customization = useAppearanceCustomStore((s) => s.customization);
  const interfaceScale = useInterfaceScaleStore((s) => s.scale);
  useEffect(() => {
    applyCustomizationToDocument(customization, resolved, palette);
    syncBrowserThemeColor();
  }, [customization, resolved, palette]);
  useEffect(() => {
    if (!isTauri) return;
    void import("@tauri-apps/api/window")
      .then(({ getCurrentWindow }) =>
        getCurrentWindow().setTheme(theme === "system" ? null : theme),
      )
      .catch(() => undefined);
  }, [theme]);
  useEffect(() => {
    void applyInterfaceScale(interfaceScale).catch(() => undefined);
  }, [interfaceScale]);
  return null;
}

function LowDeviceScaleEffect() {
  useLayoutEffect(() => {
    const root = document.documentElement;
    if (!root.classList.contains("client-windows")) return;
    const source = windowPixelRatioSource();
    if (!source) return;
    const stopFlag = watchLowDeviceScale({
      source,
      interfaceZoom: getAppliedInterfaceZoom,
      subscribeInterfaceZoom: subscribeAppliedInterfaceZoom,
      root,
    });
    let gutterSheet: HTMLStyleElement | null = null;
    let stopGutter: (() => void) | undefined;
    if (CSS.supports("selector(::-webkit-scrollbar)")) {
      gutterSheet = document.createElement("style");
      gutterSheet.textContent =
        ":is(.aui-thread-viewport, .thread-glass-cover, .aui-thread-composer-dock, .compare-pane-fade, [data-side-panel-inset]):not(.chat-full-view-dock *) {}";
      document.head.append(gutterSheet);
      const rule = gutterSheet.sheet?.cssRules[0] as CSSStyleRule | undefined;
      if (rule) {
        stopGutter = watchThreadScrollbarGutter({
          source,
          measure: measureThinScrollbar,
          style: rule.style,
        });
      }
    }
    return () => {
      stopFlag();
      stopGutter?.();
      gutterSheet?.remove();
    };
  }, []);
  return null;
}

const REDUCED_MOTION_MAP = {
  system: "user",
  on: "always",
  off: "never",
} as const;

export function AppProvider({ children }: AppProviderProps) {
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  const uiSpaceScale = useUiSpaceScale();
  const toastOffsets = getToastOffsets(
    pathname,
    isTauri,
    shouldUseCustomWindowTitlebar(),
    uiSpaceScale,
  );
  const reduceMotion = useAppearanceCustomStore(
    (s) => s.customization.reduceMotion,
  );
  useEffect(() => {
    dismissStartToasts();
  }, [pathname]);
  useEffect(() => installDismissClickStreakGuard(), []);
  useEffect(() => listenForSavedFiles(), []);
  return (
    <MotionConfig reducedMotion={REDUCED_MOTION_MAP[reduceMotion]}>
      <TooltipProvider>
        <TitleTooltipLayer />
        <AppearanceCustomizationEffect />
        <LowDeviceScaleEffect />
        <DeepLinkHandler onOpenUrls={receiveSharedRunConfigUrls} />
        <TauriWrapper>{children}</TauriWrapper>
        <SttDownloadPrompt />
        <Toaster
          position="top-right"
          visibleToasts={2}
          expand={true}
          closeButton={true}
          offset={insetPastChatSettings(toastOffsets.default)}
          mobileOffset={toastOffsets.mobile}
        />
      </TooltipProvider>
    </MotionConfig>
  );
}
