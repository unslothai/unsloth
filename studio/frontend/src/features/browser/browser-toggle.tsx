// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuShortcut,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  useShortcut,
  useShortcutLabel,
} from "@/features/settings/hooks/use-shortcut";
import { useT } from "@/i18n";
import { InternetIcon, LayoutAlignLeftIcon, LayoutAlignRightIcon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { toggleEditorPreviewTab } from "./editor-preview-tab";
import { reopenClosedTab } from "./native-support";
import { useBrowserPrefsStore } from "./prefs-store";
import { SurfaceMenuItems } from "./surface-tab";
import { usePanelRunning } from "./surfaces";
import { chatTabs, currentEntry, useBrowserStore } from "./store";

// Long enough that passing over the button, or crossing the gap to the menu, doesn't toggle it.
const HOVER_OPEN_MS = 150;
const HOVER_CLOSE_MS = 200;

type Layout = "split" | "fullView";

function openNewTab(layout: Layout) {
  const state = useBrowserStore.getState();
  state.newTab();
  if (layout === "fullView") state.setFullView(true);
}

const docked = (state: { open: boolean; floating: boolean }) => state.open && !state.floating;
const OPENING_MS = 100;
let openedAt = Number.NEGATIVE_INFINITY;
let watching = false;

// Shared: Run settings' button opens the panel, then the header's takes its place mid-way.
function watchOpening(): void {
  if (watching) return;
  watching = true;
  useBrowserStore.subscribe((state, before) => {
    if (docked(state) && !docked(before)) openedAt = performance.now();
  });
}

export function BrowserToggleButton({
  active = true,
  hideWhenOpen = true,
  holdWhileOpening = false,
  layoutControls = false,
}: {
  active?: boolean;
  hideWhenOpen?: boolean;
  /** The panel shows two frames after it opens: stay until its own button is there. */
  holdWhileOpening?: boolean;
  layoutControls?: boolean;
}) {
  const t = useT();
  const panelOpen = useBrowserStore((state) => state.open);
  // The floating window leaves the header free, so the button stays there.
  const open = useBrowserStore(docked);
  const [settled, setSettled] = useState(() => open && performance.now() - openedAt > OPENING_MS);
  // One that takes over mid-way has a frame less to wait.
  const late = useRef(open);
  useEffect(watchOpening, []);
  useEffect(() => {
    if (!open) {
      late.current = false;
      setSettled(false);
      return;
    }
    let frame = requestAnimationFrame(() => {
      if (late.current) setSettled(true);
      else frame = requestAnimationFrame(() => setSettled(true));
    });
    return () => cancelAnimationFrame(frame);
  }, [open]);
  const holding = holdWhileOpening && !settled;
  const panelOnLeft = useBrowserPrefsStore((state) => state.chatSide === "right");
  const newTabShortcut = useShortcutLabel("newBrowserTab");
  const [menuOpen, setMenuOpen] = useState(false);
  const timer = useRef<number | null>(null);
  // Focus given back when the hover menu closes without opening a tab.
  const restore = useRef<HTMLElement | null>(null);
  const openTab = (layout: Layout = "split") => {
    clearTimer();
    restore.current = null;
    setMenuOpen(false);
    openNewTab(layout);
  };
  const showPanel = () => {
    clearTimer();
    restore.current = null;
    setMenuOpen(false);
    useBrowserStore.getState().openPanel();
  };
  const showBrowser = () => {
    clearTimer();
    restore.current = null;
    setMenuOpen(false);
    const state = useBrowserStore.getState();
    const page = [...chatTabs(state)].reverse().find((tab) => currentEntry(tab).kind === "web");
    if (!page) {
      openNewTab("split");
      return;
    }
    state.activateTab(page.id);
    state.openPanel();
  };
  // The chat stays mounted on other pages: its shortcuts only work while it is shown.
  useShortcut(
    "newBrowserTab",
    (event) => {
      event.preventDefault();
      openTab();
    },
    { enabled: active },
  );
  useShortcut(
    "reopenBrowserTab",
    (event) => {
      event.preventDefault();
      reopenClosedTab();
    },
    { enabled: active },
  );
  useShortcut(
    "toggleBrowserFullView",
    (event) => {
      event.preventDefault();
      openTab("fullView");
    },
    // The floating window's own bar takes this shortcut while it is up.
    { enabled: active && layoutControls && !(hideWhenOpen && panelOpen) },
  );
  useShortcut(
    "toggleEditorPreview",
    (event) => {
      event.preventDefault();
      clearTimer();
      setMenuOpen(false);
      toggleEditorPreviewTab();
    },
    { enabled: active },
  );
  const clearTimer = () => {
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
  };
  const hoverTo = (next: boolean) => {
    clearTimer();
    timer.current = window.setTimeout(() => {
      if (next && !menuOpen && document.activeElement instanceof HTMLElement) {
        restore.current = document.activeElement;
      }
      setMenuOpen(next);
    }, next ? HOVER_OPEN_MS : HOVER_CLOSE_MS);
  };
  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
    },
    [],
  );
  useEffect(() => {
    if (!open) return;
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
    setMenuOpen(false);
  }, [open]);
  const running = usePanelRunning((state) => state.running);
  if (hideWhenOpen && open && !holding) return null;
  const label = t("browser.newTab");
  const panelLabel = t("browser.surfaces.openPanel");
  const onMouse = (handler: () => void) => (event: { pointerType: string }) => {
    if (event.pointerType === "mouse") handler();
  };
  return (
    <DropdownMenu open={menuOpen} onOpenChange={setMenuOpen} modal={false}>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          aria-label={panelLabel}
          onPointerEnter={onMouse(() => hoverTo(true))}
          onPointerLeave={onMouse(() => hoverTo(false))}
          // A press opens a tab rather than the menu; hovering, or the arrow keys, open the menu.
          onPointerDown={(event) => event.preventDefault()}
          onKeyDown={(event) => {
            if (event.key !== "Enter" && event.key !== " ") return;
            event.preventDefault();
            showPanel();
          }}
          onClick={() => showPanel()}
          className="relative flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-full text-nav-fg transition-colors hover:bg-nav-surface-hover hover:text-black focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring aria-expanded:bg-nav-surface-hover aria-expanded:text-black dark:hover:text-white dark:aria-expanded:text-white"
        >
          <HugeiconsIcon icon={panelOnLeft ? LayoutAlignLeftIcon : LayoutAlignRightIcon} strokeWidth={1.75} className="size-icon" />
          {running ? (
            <span
              data-panel-running=""
              className="absolute right-1 top-1 size-1.5 rounded-full bg-primary ring-2 ring-background"
            />
          ) : null}
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        sideOffset={6}
        data-pill-menu=""
        onPointerEnter={onMouse(clearTimer)}
        onPointerLeave={onMouse(() => hoverTo(false))}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          restore.current?.focus({ preventScroll: true });
          restore.current = null;
        }}
        className="browser-menu library-actions-menu w-56"
      >
        <DropdownMenuItem onSelect={() => openTab()}>
          <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
          {label}
          {newTabShortcut ? <DropdownMenuShortcut className="text-ui-11">{newTabShortcut}</DropdownMenuShortcut> : null}
        </DropdownMenuItem>
        <SurfaceMenuItems />
        <DropdownMenuItem onSelect={showBrowser}>
          <HugeiconsIcon icon={InternetIcon} strokeWidth={1.75} className="size-icon" />
          {t("browser.title")}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
