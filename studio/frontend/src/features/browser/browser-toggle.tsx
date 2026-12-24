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
import {
  InternetIcon,
  LayoutAlignLeftIcon,
  LayoutAlignRightIcon,
  PanelLeftIcon,
  PanelRightIcon,
  UndoIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { closeOrFloatBrowser } from "./close-browser";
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

/** One button for the panel shut and open: chat-page keeps it mounted in one place, so it never moves. */
export function BrowserToggleButton({
  active = true,
  besideChat = false,
  overlaid = false,
}: {
  active?: boolean;
  /** The panel opens beside this chat, so the button also closes it. */
  besideChat?: boolean;
  /** The panel covers the chat and has its own close button. */
  overlaid?: boolean;
}) {
  const t = useT();
  const panelOpen = useBrowserStore((state) => state.open);
  // The floating window leaves the header free, so the button still opens.
  const open = useBrowserStore(docked);
  const closes = open && besideChat;
  const panelOnLeft = useBrowserPrefsStore((state) => state.chatSide === "right");
  const reopenShortcut = useShortcutLabel("reopenBrowserTab");
  const canReopen = useBrowserStore((state) => state.closed.some((item) => item.tab.chat === state.chat));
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
  const togglePanel = () => {
    clearTimer();
    restore.current = null;
    setMenuOpen(false);
    if (closes) closeOrFloatBrowser();
    else useBrowserStore.getState().openPanel();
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
    { enabled: active && besideChat && !panelOpen },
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
  if (overlaid && open) return null;
  const panelLabel = t(closes ? "browser.surfaces.closePanel" : "browser.surfaces.openPanel");
  const panelIcon = closes
    ? panelOnLeft ? PanelLeftIcon : PanelRightIcon
    : panelOnLeft ? LayoutAlignLeftIcon : LayoutAlignRightIcon;
  const onMouse = (handler: () => void) => (event: { pointerType: string }) => {
    if (event.pointerType === "mouse") handler();
  };
  return (
    <DropdownMenu open={menuOpen} onOpenChange={(next) => setMenuOpen(next && !closes)} modal={false}>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          aria-label={panelLabel}
          title={closes ? panelLabel : undefined}
          // No menu while it closes the panel.
          {...(closes ? { "aria-haspopup": undefined, "aria-expanded": undefined } : null)}
          onPointerEnter={onMouse(() => !closes && hoverTo(true))}
          onPointerLeave={onMouse(() => hoverTo(false))}
          // A press opens or shuts the panel; hovering, or the arrow keys, open the menu.
          onPointerDown={(event) => event.preventDefault()}
          onKeyDown={(event) => {
            if (event.key !== "Enter" && event.key !== " ") return;
            event.preventDefault();
            togglePanel();
          }}
          onClick={() => togglePanel()}
          className="relative flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-full text-nav-fg transition-colors hover:bg-nav-surface-hover hover:text-black focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring aria-expanded:bg-nav-surface-hover aria-expanded:text-black dark:hover:text-white dark:aria-expanded:text-white"
        >
          <HugeiconsIcon icon={panelIcon} strokeWidth={1.75} className="size-icon" />
          {running && !closes ? (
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
        <DropdownMenuItem onSelect={showBrowser}>
          <HugeiconsIcon icon={InternetIcon} strokeWidth={1.75} className="size-icon" />
          {t("browser.title")}
        </DropdownMenuItem>
        <SurfaceMenuItems />
        {canReopen ? (
          <DropdownMenuItem onSelect={reopenClosedTab}>
            <HugeiconsIcon icon={UndoIcon} strokeWidth={1.75} className="size-icon" />
            {t("settings.keyboardShortcuts.actions.reopenBrowserTab.label")}
            {reopenShortcut ? <DropdownMenuShortcut className="text-ui-11">{reopenShortcut}</DropdownMenuShortcut> : null}
          </DropdownMenuItem>
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
