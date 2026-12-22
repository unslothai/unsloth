// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  getViewportBackdropOpen,
  getViewportBackdropTone,
  subscribeViewportBackdrop,
} from "@/components/tauri/viewport-backdrop";
import { useIsMobileShell } from "@/hooks/use-mobile";
import { useSidebarPin } from "@/hooks/use-sidebar-pin";
import { useSidebarWidth } from "@/hooks/use-sidebar-width";
import { useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { setDesktopFullscreen } from "@/lib/desktop-fullscreen";
import { cn } from "@/lib/utils";
import { Z_LAYER } from "@/lib/z-layers";
import { LayoutAlignLeftIcon, PanelLeftIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { Window as TauriWindow } from "@tauri-apps/api/window";
import { ArrowLeft, ArrowRight } from "lucide-react";
import {
  type MouseEvent,
  type PointerEvent,
  type ReactElement,
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";

const CUSTOM_TITLEBAR_PLATFORMS = ["win", "linux", "x11"] as const;

function subscribeNever(): () => void {
  return () => undefined;
}

function noBackdropTone(): null {
  return null;
}

function backdropClosed(): boolean {
  return false;
}

type WindowResizeDirection =
  | "East"
  | "North"
  | "NorthEast"
  | "NorthWest"
  | "South"
  | "SouthEast"
  | "SouthWest"
  | "West";

type NavigatorWithUserAgentData = Navigator & {
  userAgentData?: {
    platform?: string;
  };
};

export function getClientPlatform(): string {
  if (typeof navigator === "undefined") {
    return "";
  }
  const nav = navigator as NavigatorWithUserAgentData;
  return (
    nav.userAgentData?.platform ??
    navigator.platform ??
    navigator.userAgent
  ).toLowerCase();
}

export function shouldUseCustomWindowTitlebar(): boolean {
  if (!isTauri) {
    return false;
  }
  const platform = getClientPlatform();
  if (!platform || platform.includes("mac")) {
    return false;
  }
  return CUSTOM_TITLEBAR_PLATFORMS.some((token) => platform.includes(token));
}


export function shouldUseNativeMacWindowTitlebar(): boolean {
  if (!isTauri) {
    return false;
  }
  return getClientPlatform().includes("mac");
}

/** A dialog's overlay covers the page's own drag regions, so this one sits above it. */
export function NativeMacModalDragRegion() {
  const open = useSyncExternalStore(
    subscribeViewportBackdrop,
    getViewportBackdropOpen,
    backdropClosed,
  );
  if (!open) return null;
  return (
    <div
      data-tauri-drag-region={true}
      data-window-chrome=""
      aria-hidden="true"
      className="pointer-events-auto modal-pe-live fixed inset-x-0 top-0 z-[60] h-[var(--studio-mac-titlebar-height,34px)] select-none"
    />
  );
}

async function getAppWindow(): Promise<TauriWindow> {
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  return getCurrentWindow();
}

/** Windows' 10-DIP caption glyph, snapped to device pixels to stay crisp at fractional scales. */
function CaptionGlyph({
  kind,
}: {
  kind: "minimize" | "maximize" | "restore" | "close";
}): ReactElement {
  const [scale, setScale] = useState(() => window.devicePixelRatio || 1);
  useEffect(() => {
    const update = () => setScale(window.devicePixelRatio || 1);
    window.addEventListener("resize", update);
    return () => window.removeEventListener("resize", update);
  }, []);
  const pixels = Math.round(10 * scale);
  const strokePixels = Math.max(1, Math.round(scale));
  const stroke = (strokePixels * 10) / pixels;
  const inset = stroke / 2;
  const edge = 10 - inset;
  // minimize sits on whole device pixel rows, so its line stays one solid row
  const middle =
    ((Math.round((pixels - strokePixels) / 2) + strokePixels / 2) * 10) /
    pixels;
  const corner = Math.min(2, 2.5 - inset);
  // round caps overshoot their endpoints, so the x ends pull in to keep its old size
  const tip = inset * 1.5;
  // the x's tapered tips read 0.365 strokes narrower than the others' ends, so those shift right by that in whole device pixels
  const nudge =
    kind === "close" ? 0 : (Math.round(0.365 * strokePixels) * 10) / pixels;
  return (
    <svg
      aria-hidden="true"
      width={pixels / scale}
      height={pixels / scale}
      viewBox="0 0 10 10"
      overflow="visible"
      fill="none"
      stroke="currentColor"
      strokeWidth={stroke}
      strokeLinecap="round"
      strokeLinejoin="round"
      className="shrink-0"
    >
      <g transform={`translate(${nudge} 0)`}>
        {kind === "minimize" && <path d={`M${inset} ${middle}H${edge}`} />}
        {kind === "maximize" && (
          <rect
            x={inset}
            y={inset}
            width={10 - stroke}
            height={10 - stroke}
            rx="2"
          />
        )}
        {kind === "restore" && (
          <>
            <path
              d={`M2.5 2.5V${inset + corner}A${corner} ${corner} 0 0 1 ${2.5 + corner} ${inset}H${edge - corner}A${corner} ${corner} 0 0 1 ${edge} ${inset + corner}V${7.5 - corner}A${corner} ${corner} 0 0 1 ${edge - corner} 7.5H7.5`}
            />
            <rect
              x={inset}
              y="2.5"
              width={7.5 - inset}
              height={7.5 - inset}
              rx="2"
            />
          </>
        )}
        {kind === "close" && (
          <path
            d={`M${tip} ${tip}L${10 - tip} ${10 - tip}M${10 - tip} ${tip}L${tip} ${10 - tip}`}
          />
        )}
      </g>
    </svg>
  );
}

function WindowControlButton({
  label,
  className,
  onClick,
  children,
}: {
  label: string;
  className?: string;
  onClick: () => void;
  children: ReactNode;
}): ReactElement {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      onClick={onClick}
      className={cn(
        "relative z-[80] inline-flex h-full w-[46px] shrink-0 items-center justify-center transition-colors hover:bg-nav-surface-hover focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring",
        className,
      )}
    >
      {children}
    </button>
  );
}

export function DesktopTitlebarNavigation({
  expanded,
  onToggleSidebar,
  className,
  showSidebarToggle = true,
}: {
  expanded: boolean;
  onToggleSidebar: () => void;
  className?: string;
  /** Off in mobile, where Navbar's SidebarTrigger owns the slot; a spacer holds it open. */
  showSidebarToggle?: boolean;
}): ReactElement {
  const t = useT();
  const stopTitlebarDrag = (event: MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation();
  };
  // Fixed size: the titlebar band is a fixed 34px while the slot scales.
  const buttonClass =
    "inline-flex size-[30px] shrink-0 items-center justify-center rounded-[10px] text-nav-icon-idle dark:text-nav-fg-muted transition-colors hover:bg-nav-surface-hover hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";
  const customTitlebar = shouldUseCustomWindowTitlebar();
  const iconClass = customTitlebar
    ? "size-[18px]"
    : "size-icon !size-[calc(var(--icon-size)+1px)]";

  return (
    <div
      className={cn(
        "flex mt-[var(--studio-titlebar-navigation-margin-top,0px)] translate-y-[var(--studio-titlebar-navigation-offset-y,0px)] items-center",
        customTitlebar ? "gap-[4px]" : "gap-0.5",
        className,
      )}
      role="toolbar"
      aria-label={t("desktopShell.navigation")}
      data-titlebar-nav=""
    >
      {showSidebarToggle ? (
        <button
          type="button"
          title={expanded ? t("desktopShell.collapseSidebar") : t("desktopShell.expandSidebar")}
          aria-label={expanded ? t("desktopShell.collapseSidebar") : t("desktopShell.expandSidebar")}
          onMouseDown={stopTitlebarDrag}
          onDoubleClick={stopTitlebarDrag}
          onClick={(event) => {
            event.stopPropagation();
            onToggleSidebar();
          }}
          className={buttonClass}
        >
          <HugeiconsIcon
            icon={expanded ? PanelLeftIcon : LayoutAlignLeftIcon}
            strokeWidth={1.75}
            className={iconClass}
          />
        </button>
      ) : (
        // Holds the navbar trigger's slot at the button's fixed, unscaled size.
        <div aria-hidden="true" className="size-[30px] shrink-0" />
      )}
      <button
        type="button"
        title={t("desktopShell.goBack")}
        aria-label={t("desktopShell.goBack")}
        onMouseDown={stopTitlebarDrag}
        onDoubleClick={stopTitlebarDrag}
        onClick={(event) => {
          event.stopPropagation();
          window.history.back();
        }}
        className={buttonClass}
      >
        <ArrowLeft
          aria-hidden="true"
          strokeWidth={1.75}
          className={iconClass}
        />
      </button>
      <button
        type="button"
        title={t("desktopShell.goForward")}
        aria-label={t("desktopShell.goForward")}
        onMouseDown={stopTitlebarDrag}
        onDoubleClick={stopTitlebarDrag}
        onClick={(event) => {
          event.stopPropagation();
          window.history.forward();
        }}
        className={buttonClass}
      >
        <ArrowRight
          aria-hidden="true"
          strokeWidth={1.75}
          className={iconClass}
        />
      </button>
    </div>
  );
}

// How long the revealed fullscreen titlebar lingers after the pointer leaves it.
const FULLSCREEN_TITLEBAR_HIDE_DELAY_MS = 400;

export function WindowTitlebar({
  showSidebarSurface = false,
  fullscreen = false,
}: {
  showSidebarSurface?: boolean;
  /** Fullscreen: the bar hides and slides back in over the content from the top edge. */
  fullscreen?: boolean;
}): ReactElement | null {
  const t = useT();
  const [enabled] = useState(shouldUseCustomWindowTitlebar);
  const [maximized, setMaximized] = useState(false);
  const [focused, setFocused] = useState(true);
  const [revealed, setRevealed] = useState(false);
  // Entering or leaving fullscreen starts with the bar hidden again.
  const [revealFullscreen, setRevealFullscreen] = useState(fullscreen);
  if (revealFullscreen !== fullscreen) {
    setRevealFullscreen(fullscreen);
    setRevealed(false);
  }
  const titlebarRef = useRef<HTMLElement | null>(null);
  const hideTimer = useRef<number | null>(null);
  const cancelHide = useCallback(() => {
    if (hideTimer.current !== null) {
      window.clearTimeout(hideTimer.current);
      hideTimer.current = null;
    }
  }, []);
  const reveal = useCallback(() => {
    cancelHide();
    setRevealed(true);
  }, [cancelHide]);
  const scheduleHide = useCallback(() => {
    cancelHide();
    hideTimer.current = window.setTimeout(() => {
      hideTimer.current = null;
      if (titlebarRef.current?.matches(":hover, :focus-within")) return;
      setRevealed(false);
    }, FULLSCREEN_TITLEBAR_HIDE_DELAY_MS);
  }, [cancelHide]);
  const revealFromEdge = useCallback(() => {
    setRevealed(true);
    scheduleHide();
  }, [scheduleHide]);
  useEffect(() => cancelHide, [fullscreen, cancelHide]);
  const backdropOpen = useSyncExternalStore(
    enabled ? subscribeViewportBackdrop : subscribeNever,
    enabled ? getViewportBackdropOpen : backdropClosed,
    backdropClosed,
  );
  const backdropTone = useSyncExternalStore(
    enabled ? subscribeViewportBackdrop : subscribeNever,
    enabled ? getViewportBackdropTone : noBackdropTone,
    noBackdropTone,
  );
  const { pinned, togglePinned } = useSidebarPin();
  // Outside SidebarProvider, so read the same media query the provider does.
  const isMobile = useIsMobileShell();

  const maximizeRefreshSequence = useRef(0);
  const maximizeRefreshTimer = useRef<number | null>(null);
  // Outside the sidebar wrapper, so --sidebar-width is not inherited; read the store instead.
  const { width, scale: widthScale } = useSidebarWidth();
  const sidebarWidth = showSidebarSurface
    ? pinned
      ? // The live value only exists mid-drag; otherwise the committed width.
        `var(--studio-sidebar-live-width, ${width * widthScale}px)`
      : "var(--studio-sidebar-collapsed-width,3rem)"
    : "0px";

  // The slot's padding and gaps scale while its buttons do not; the drag region starts at its end.
  const titlebarNavigationWidth =
    showSidebarSurface && !pinned
      ? "max(7rem, calc(7rem * var(--ui-space-scale, 1)))"
      : sidebarWidth;
  const cornerLeft = `calc(${sidebarWidth} - 1px)`;

  const refreshMaximized = useCallback(async () => {
    if (!enabled) {
      return;
    }
    const refreshSequence = ++maximizeRefreshSequence.current;
    try {
      const appWindow = await getAppWindow();
      const nextMaximized = await appWindow.isMaximized();
      if (refreshSequence === maximizeRefreshSequence.current) {
        setMaximized(nextMaximized);
      }
    } catch {
      // Window permission not ready yet: keep previous visual state.
    }
  }, [enabled]);

  const scheduleMaximizedRefresh = useCallback(() => {
    if (maximizeRefreshTimer.current !== null) {
      window.clearTimeout(maximizeRefreshTimer.current);
    }
    maximizeRefreshTimer.current = window.setTimeout(() => {
      maximizeRefreshTimer.current = null;
      refreshMaximized().catch(() => undefined);
    }, 80);
  }, [refreshMaximized]);

  useEffect(() => {
    if (!enabled) {
      return;
    }
    let mounted = true;
    let unlistenResize: (() => void) | undefined;
    let unlistenFocus: (() => void) | undefined;

    const setupWindowListeners = async () => {
      try {
        const appWindow = await getAppWindow();
        if (!mounted) {
          return;
        }
        setMaximized(await appWindow.isMaximized());
        unlistenResize = await appWindow.onResized(() => {
          scheduleMaximizedRefresh();
        });
        unlistenFocus = await appWindow.onFocusChanged(({ payload }) => {
          setFocused(payload);
          scheduleMaximizedRefresh();
        });
      } catch {
        // Missing capabilities should not break the rest of the app shell.
      }
    };

    setupWindowListeners().catch(() => undefined);

    return () => {
      mounted = false;

      maximizeRefreshSequence.current += 1;
      if (maximizeRefreshTimer.current !== null) {
        window.clearTimeout(maximizeRefreshTimer.current);
        maximizeRefreshTimer.current = null;
      }
      unlistenResize?.();
      unlistenFocus?.();
    };
  }, [enabled, refreshMaximized, scheduleMaximizedRefresh]);

  const runWindowAction = useCallback(
    (action: (appWindow: TauriWindow) => Promise<void>) => {
      const runAction = async () => {
        try {
          const appWindow = await getAppWindow();
          await action(appWindow);
          scheduleMaximizedRefresh();
        } catch {
          // Keep custom chrome inert rather than throwing into React on denied commands.
        }
      };

      runAction().catch(() => undefined);
    },
    [scheduleMaximizedRefresh],
  );

  const handleDragMouseDown = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      // A fullscreen window cannot be moved or maximized from its titlebar.
      if (fullscreen || event.button !== 0 || event.detail > 1) {
        return;
      }
      runWindowAction((appWindow) => appWindow.startDragging());
    },
    [fullscreen, runWindowAction],
  );

  const handleDragDoubleClick = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (fullscreen || event.button !== 0) {
        return;
      }
      runWindowAction((appWindow) => appWindow.toggleMaximize());
    },
    [fullscreen, runWindowAction],
  );

  // pointerdown: Radix dismisses modals on pointerdown, which fires before mousedown.
  const handleResizePointerDown = useCallback(
    (direction: WindowResizeDirection) =>
      (event: PointerEvent<HTMLDivElement>) => {
        if (event.button !== 0) {
          return;
        }
        event.preventDefault();
        event.stopPropagation();
        runWindowAction(async (appWindow) => {
          if (!(await appWindow.isResizable())) {
            return;
          }
          await appWindow.startResizeDragging(direction);
        });
      },
    [runWindowAction],
  );

  if (!enabled) {
    return null;
  }

  return (
    <>
      {fullscreen && !revealed && (
        // Touching the top edge brings the hidden titlebar back, as browsers do in fullscreen.
        <div
          aria-hidden="true"
          data-slot="window-titlebar-reveal-edge"
          className="modal-pe-live pointer-events-auto fixed inset-x-0 top-0 h-[3px]"
          style={{ zIndex: Z_LAYER.WINDOW_RESIZE_EDGE }}
          onPointerEnter={revealFromEdge}
          onPointerMove={revealFromEdge}
        />
      )}
      {showSidebarSurface && !fullscreen && (
        <div
          data-slot="window-titlebar-decoration"
          // Marks a consumer of --studio-sidebar-live-width, so scoped writes land here, not on <html>.
          data-titlebar-live-width-scope=""
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 top-[var(--studio-custom-titlebar-height)] z-[45] h-[12px]"
        >
          {pinned && (
            <div
              className="absolute top-0 size-[12px] bg-[radial-gradient(circle_at_100%_100%,transparent_11px,var(--color-sidebar)_12px)]"
              style={{ left: cornerLeft }}
            />
          )}
          {/* Borders for edge and corner: they snap to device pixels where a 1px box blurs. Pinned, they
              are also the sidebar's full-height edge (app-sidebar drops border-r; dark has none). Dark
              hides them: any visible border there is lighter than both surfaces and reads as a white seam. */}
          <div
            className={cn(
              "absolute top-0 right-0 h-[12px] border-t border-sidebar-edge dark:border-transparent",
              pinned && "rounded-tl-md border-l",
            )}
            style={{ left: pinned ? cornerLeft : 0 }}
          />
          {pinned && (
            <div
              className="absolute top-[12px] h-[calc(100dvh-var(--studio-custom-titlebar-height)-12px)] w-0 border-l border-sidebar-edge dark:border-transparent"
              style={{ left: cornerLeft }}
            />
          )}
        </div>
      )}
      <header
        ref={titlebarRef}
        className={cn(
          "modal-pe-live pointer-events-none absolute inset-x-0 top-0 z-[70] h-[var(--studio-custom-titlebar-height)] select-none text-foreground",
          showSidebarSurface && "bg-sidebar text-sidebar-foreground",
          fullscreen &&
            "pointer-events-auto h-[34px] border-b border-sidebar-edge shadow-sm transition-transform duration-200 ease-out motion-reduce:transition-none",
          fullscreen && !showSidebarSurface && "bg-background",
          fullscreen &&
            !revealed &&
            "-translate-y-full border-transparent shadow-none",
        )}
        data-fullscreen={fullscreen || undefined}
        data-revealed={(fullscreen && revealed) || undefined}
        onPointerEnter={fullscreen ? reveal : undefined}
        onPointerLeave={fullscreen ? scheduleHide : undefined}
        // Tabbing into the hidden bar shows it; it hides again once focus leaves.
        onFocus={fullscreen ? reveal : undefined}
        onBlur={
          fullscreen
            ? (event) => {
                const next = event.relatedTarget as Node | null;
                if (!event.currentTarget.contains(next)) scheduleHide();
              }
            : undefined
        }
        data-titlebar-live-width-scope=""
        data-slot="window-titlebar"
        data-wallpaper-sidebar-pinned={showSidebarSurface && pinned || undefined}
        data-viewport-backdrop-open={backdropOpen ? "" : undefined}
        data-viewport-backdrop-tone={backdropTone ?? undefined}
        aria-label={t("desktopShell.titlebar")}
      >
        {showSidebarSurface && (
          <div
            data-wallpaper-chrome-controls=""
            // Glyph in the sidebar's icon column, over New chat's pencil: 19px in, less 6px padding.
            className="pointer-events-auto absolute left-0 top-0 flex h-full min-w-0 items-center pl-[calc(4.75*var(--spacing)-6px)]"
            style={{ width: titlebarNavigationWidth }}
            onMouseDown={handleDragMouseDown}
            onDoubleClick={handleDragDoubleClick}
          >
            <div data-window-chrome="" aria-hidden="true" className="absolute inset-0" />
            <DesktopTitlebarNavigation
              className="relative"
              expanded={pinned}
              onToggleSidebar={togglePinned}
              showSidebarToggle={!isMobile}
            />
          </div>
        )}
        <div
          data-slot="window-titlebar-drag"
          data-window-chrome=""
          className="pointer-events-auto absolute top-0 h-full"
          style={{
            left: titlebarNavigationWidth,
            right: "var(--studio-window-control-inset,138px)",
          }}
          onMouseDown={handleDragMouseDown}
          onDoubleClick={handleDragDoubleClick}
          aria-hidden="true"
        />
        <div
          className={cn(
            // Keep native window actions crisp above the visual modal backdrop.
            "pointer-events-auto absolute right-0 top-0 z-[100] flex h-full",
            focused ? "text-foreground" : "text-muted-foreground",
          )}
          data-wallpaper-chrome-controls=""
          data-window-chrome=""
          role="toolbar"
          aria-label={t("desktopShell.windowControls")}
        >
          <WindowControlButton
            label={t("desktopShell.minimize")}
            onClick={() => runWindowAction((appWindow) => appWindow.minimize())}
          >
            <CaptionGlyph kind="minimize" />
          </WindowControlButton>
          <WindowControlButton
            label={
              fullscreen || maximized
                ? t("desktopShell.restore")
                : t("desktopShell.maximize")
            }
            onClick={() =>
              fullscreen
                ? setDesktopFullscreen(false).catch(() => undefined)
                : runWindowAction((appWindow) => appWindow.toggleMaximize())
            }
          >
            <CaptionGlyph kind={fullscreen || maximized ? "restore" : "maximize"} />
          </WindowControlButton>
          <WindowControlButton
            label={t("desktopShell.close")}
            // No optimistic overlay: a quit confirmation may still be asking; Rust raises the overlay.
            onClick={() => runWindowAction((appWindow) => appWindow.close())}
            className="hover:bg-[#c42b1c] hover:text-white active:bg-[#c42b1c]/90"
          >
            <CaptionGlyph kind="close" />
          </WindowControlButton>
        </div>
      </header>
      {/* Maximized or fullscreen: no edges to resize, and the corner belongs to Close. */}
      {!maximized && !fullscreen && (
        <>
          <div
            aria-hidden="true"
            className="modal-pe-live pointer-events-auto fixed inset-x-2 top-0 h-1 cursor-n-resize"
            style={{ zIndex: Z_LAYER.WINDOW_RESIZE_EDGE }}
            onPointerDown={handleResizePointerDown("North")}
          />
          {/* resize grips stay above dialogs and notifications. */}
          <div
            aria-hidden="true"
            className="modal-pe-live pointer-events-auto fixed inset-x-2 bottom-0 h-1 cursor-s-resize"
            style={{ zIndex: Z_LAYER.WINDOW_RESIZE_EDGE }}
            onPointerDown={handleResizePointerDown("South")}
          />
          <div
            aria-hidden="true"
            className="modal-pe-live pointer-events-auto fixed inset-y-2 left-0 w-1 cursor-w-resize"
            style={{ zIndex: Z_LAYER.WINDOW_RESIZE_EDGE }}
            onPointerDown={handleResizePointerDown("West")}
          />
          <div
            aria-hidden="true"
            className="modal-pe-live pointer-events-auto fixed inset-y-2 right-0 w-1 cursor-e-resize"
            style={{ zIndex: Z_LAYER.WINDOW_RESIZE_EDGE }}
            onPointerDown={handleResizePointerDown("East")}
          />
          <div
            aria-hidden="true"
            className="modal-pe-live pointer-events-auto fixed left-0 top-0 size-3 cursor-nw-resize"
            style={{ zIndex: Z_LAYER.WINDOW_RESIZE_EDGE }}
            onPointerDown={handleResizePointerDown("NorthWest")}
          />
          <div
            aria-hidden="true"
            className="modal-pe-live pointer-events-auto fixed right-0 top-0 size-3 cursor-ne-resize"
            style={{
              zIndex: Z_LAYER.WINDOW_RESIZE_EDGE,
              // keep the resize corner outside the close button.
              clipPath:
                "polygon(0 0, 100% 0, 100% 100%, calc(100% - 0.25rem) 100%, calc(100% - 0.25rem) 0.25rem, 0 0.25rem)",
            }}
            onPointerDown={handleResizePointerDown("NorthEast")}
          />
          <div
            aria-hidden="true"
            className="modal-pe-live pointer-events-auto fixed bottom-0 left-0 size-3 cursor-sw-resize"
            style={{ zIndex: Z_LAYER.WINDOW_RESIZE_EDGE }}
            onPointerDown={handleResizePointerDown("SouthWest")}
          />
          <div
            aria-hidden="true"
            className="modal-pe-live pointer-events-auto fixed bottom-0 right-0 size-3 cursor-se-resize"
            style={{ zIndex: Z_LAYER.WINDOW_RESIZE_EDGE }}
            onPointerDown={handleResizePointerDown("SouthEast")}
          />
        </>
      )}
    </>
  );
}
