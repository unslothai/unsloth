// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { AppMenuAction } from "@/app/app-menu-chords";
import { runAppMenuAction, useAppMenuState } from "@/app/app-menu-state";
import { isImeComposing } from "@/features/settings/hooks/use-shortcut";
import {
  formatBindingValueLabel,
  matchesBinding,
  parseBinding,
} from "@/features/settings/lib/keyboard-shortcuts";
import {
  shortcutOwningBinding,
  useKeyboardShortcutsStore,
} from "@/features/settings/stores/keyboard-shortcuts-store";
import { type TranslationKey, useT } from "@/i18n";
import {
  type EditCommand,
  type EditTarget,
  canEdit,
  captureEditTarget,
  restoreEditTarget,
  runEditCommand,
} from "@/lib/desktop-edit-commands";
import { setDesktopFullscreen } from "@/lib/desktop-fullscreen";
import { Menubar } from "radix-ui";
import { type ReactElement, useEffect, useRef, useState } from "react";

type WindowAction = "close-window" | "quit" | "reload" | "full-screen";
type Item =
  | { action: AppMenuAction; label: TranslationKey }
  | { edit: EditCommand; label: TranslationKey; chord?: string }
  | { window: WindowAction; label: TranslationKey; chord?: string };

/** Keep the shared items in step with src-tauri/src/app_menu.rs. */
const MENUS: { id: string; label: TranslationKey; groups: Item[][] }[] = [
  {
    id: "file",
    label: "desktopShell.menus.file",
    groups: [
      [
        { action: "new-chat", label: "desktopShell.menus.newChat" },
        { action: "new-temporary-chat", label: "desktopShell.menus.newTemporaryChat" },
        { action: "new-project", label: "desktopShell.menus.newProject" },
      ],
      [{ action: "open-folder", label: "desktopShell.menus.openFolder" }],
      [{ window: "close-window", label: "desktopShell.menus.close", chord: "Mod+KeyW" }],
      [
        { action: "log-out", label: "desktopShell.menus.logOut" },
        { window: "quit", label: "desktopShell.menus.quit", chord: "Mod+KeyQ" },
      ],
    ],
  },
  {
    id: "edit",
    label: "desktopShell.menus.edit",
    groups: [
      [
        { edit: "undo", label: "desktopShell.menus.undo", chord: "Mod+KeyZ" },
        { edit: "redo", label: "desktopShell.menus.redo", chord: "Mod+KeyY" },
      ],
      [
        { edit: "cut", label: "desktopShell.menus.cut", chord: "Mod+KeyX" },
        { edit: "copy", label: "desktopShell.menus.copy", chord: "Mod+KeyC" },
        { edit: "paste", label: "desktopShell.menus.paste", chord: "Mod+KeyV" },
        { edit: "delete", label: "desktopShell.menus.delete" },
      ],
      [{ edit: "selectAll", label: "desktopShell.menus.selectAll", chord: "Mod+KeyA" }],
      [{ action: "open-settings", label: "desktopShell.menus.settings" }],
    ],
  },
  {
    id: "view",
    label: "desktopShell.menus.view",
    groups: [
      [
        { action: "toggle-sidebar", label: "desktopShell.menus.toggleSidebar" },
        { action: "toggle-side-panel", label: "desktopShell.menus.toggleSidePanel" },
        { action: "new-browser-tab", label: "desktopShell.menus.newBrowserTab" },
      ],
      [{ action: "find", label: "desktopShell.menus.find" }],
      [
        { action: "back", label: "desktopShell.menus.back" },
        { action: "forward", label: "desktopShell.menus.forward" },
      ],
      [
        { action: "previous-chat", label: "desktopShell.menus.previousChat" },
        { action: "next-chat", label: "desktopShell.menus.nextChat" },
      ],
      [
        { action: "zoom-in", label: "desktopShell.menus.zoomIn" },
        { action: "zoom-out", label: "desktopShell.menus.zoomOut" },
        { action: "actual-size", label: "desktopShell.menus.actualSize" },
      ],
      [
        { window: "reload", label: "desktopShell.menus.reload" },
        { window: "full-screen", label: "desktopShell.menus.fullScreen", chord: "F11" },
      ],
    ],
  },
  {
    id: "go",
    label: "desktopShell.menus.go",
    groups: [
      [
        { action: "go-chat", label: "shell.commandPalette.chat" },
        { action: "go-projects", label: "shell.navigation.projects" },
        { action: "go-library", label: "shell.navigation.library" },
        { action: "go-hub", label: "shell.navigation.hub" },
        { action: "go-train", label: "shell.navigation.train" },
        { action: "go-recipes", label: "shell.navigation.recipes" },
        { action: "go-images", label: "shell.navigation.images" },
        { action: "go-video", label: "shell.navigation.video" },
        { action: "go-audio", label: "shell.navigation.audio" },
        { action: "go-export", label: "shell.navigation.export" },
      ],
    ],
  },
  {
    id: "help",
    label: "desktopShell.menus.help",
    groups: [
      [
        { action: "help-documentation", label: "shell.helpMenu.documentation" },
        { action: "help-keyboard-shortcuts", label: "shell.helpMenu.keyboardShortcuts" },
        { action: "help-whats-new", label: "shell.helpMenu.whatsNew" },
      ],
      [
        { action: "help-troubleshooting", label: "shell.helpMenu.troubleshooting" },
        { action: "help-system-status", label: "shell.helpMenu.systemStatus" },
        { action: "help-send-feedback", label: "shell.helpMenu.sendFeedback" },
      ],
      [
        { action: "check-for-updates", label: "desktopShell.menus.checkForUpdates" },
        { action: "settings-about", label: "shell.helpMenu.about" },
      ],
    ],
  },
];

function runWindowAction(action: WindowAction): void {
  const failed = (error: unknown) => console.error(`Could not run ${action}`, error);
  switch (action) {
    case "close-window":
      // The caption button's close, so close-to-tray and quit confirmations still apply.
      void import("@tauri-apps/api/window")
        .then(({ getCurrentWindow }) => getCurrentWindow().close())
        .catch(failed);
      return;
    case "quit":
      void import("@tauri-apps/api/core").then(({ invoke }) => invoke("quit_app")).catch(failed);
      return;
    case "reload":
      window.location.reload();
      return;
    case "full-screen":
      setDesktopFullscreen().catch(failed);
  }
}

const chordTaken = (chord: string) =>
  shortcutOwningBinding(useKeyboardShortcutsStore.getState().overrides, chord) !== null;

/** A fresh press of `chord` that nothing else, a user shortcut included, has claimed. */
export function menuKeyPressed(event: KeyboardEvent, chord: string): boolean {
  if (event.defaultPrevented || event.repeat || isImeComposing(event)) return false;
  const binding = parseBinding(chord);
  return binding !== null && matchesBinding(binding, event) && !chordTaken(chord);
}

export const CLOSE_CHORD = "Mod+KeyW";

/** macOS answers these from its native menu; the rest of the chords shown have their own listeners. */
const MENU_KEYS: [chord: string, run: () => unknown][] = [
  ["Mod+KeyO", () => runAppMenuAction("open-folder")],
  ["Mod+BracketLeft", () => runAppMenuAction("back")],
  ["Mod+BracketRight", () => runAppMenuAction("forward")],
  [CLOSE_CHORD, () => runWindowAction("close-window")],
  ["Mod+KeyQ", () => runWindowAction("quit")],
];

function useMenuKeys(): void {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const match = MENU_KEYS.find(([chord]) => menuKeyPressed(event, chord));
      if (!match || match[1]() === false) return;
      event.preventDefault();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);
}

const NO_TARGET: EditTarget = { element: null, editable: false, selected: false, range: null };

export function TitlebarMenus({ onClosed }: { onClosed?: () => void }): ReactElement {
  const t = useT();
  const enabled = useAppMenuState((s) => s.enabled);
  const labels = useAppMenuState((s) => s.labels);
  const overrides = useKeyboardShortcutsStore((s) => s.overrides);
  const [open, setOpen] = useState("");
  const [target, setTarget] = useState(NO_TARGET);
  const openRef = useRef("");
  const pending = useRef<(() => void) | null>(null);
  useMenuKeys();

  const changeOpen = (next: string) => {
    openRef.current = next;
    setOpen(next);
  };
  const capture = (active?: Element | null) => {
    if (!openRef.current) setTarget(captureEditTarget(active));
  };

  const describe = (item: Item) => {
    if ("action" in item)
      return {
        disabled: !enabled.includes(item.action),
        shortcut: labels[item.action] ?? null,
        run: () => void runAppMenuAction(item.action),
      };
    const shortcut =
      item.chord && shortcutOwningBinding(overrides, item.chord) === null
        ? formatBindingValueLabel(item.chord)
        : null;
    return "edit" in item
      ? { disabled: !canEdit(item.edit, target), shortcut, run: () => runEditCommand(item.edit, chordTaken) }
      : { disabled: false, shortcut, run: () => runWindowAction(item.window) };
  };

  return (
    <Menubar.Root
      value={open}
      onValueChange={changeOpen}
      loop={true}
      aria-label={t("desktopShell.menus.label")}
      data-slot="window-titlebar-menus"
      data-wallpaper-chrome-controls=""
      data-window-chrome=""
      // Menus that do not fit wrap out of sight rather than run under the window controls.
      className="pointer-events-none absolute left-[calc(102px+4px*var(--ui-space-scale,1))] right-[calc(var(--studio-window-control-inset,138px)+8px)] z-[1] flex flex-wrap gap-x-1 overflow-clip"
      // Fixed like the title bar, which does not follow the UI font size.
      style={{ top: 6, height: 24 }}
      onPointerDownCapture={() => capture()}
      onFocusCapture={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) capture(event.relatedTarget);
      }}
    >
      {MENUS.map((menu) => (
        <Menubar.Menu key={menu.id} value={menu.id}>
          <Menubar.Trigger className="pointer-events-auto inline-flex h-full shrink-0 cursor-default items-center rounded-[7px] px-2.5 text-ui-13 text-nav-fg-muted outline-none transition-colors hover:bg-nav-surface-hover hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring data-[state=open]:bg-nav-surface-hover data-[state=open]:text-foreground">
            {t(menu.label)}
          </Menubar.Trigger>
          <Menubar.Portal>
            <Menubar.Content
              align="start"
              sideOffset={3}
              collisionPadding={8}
              data-slot="dropdown-menu-content"
              // Using a menu must not dismiss the dialog it acts on.
              data-window-chrome=""
              className="z-[100] max-h-(--radix-menubar-content-available-height) w-max min-w-[calc(216px*var(--ui-space-scale,1))] max-w-[calc(100vw-16px)] overflow-y-auto overflow-x-hidden bg-popover p-1 text-popover-foreground outline-none"
              onCloseAutoFocus={(event) => {
                event.preventDefault();
                // Moved on to the next menu, which now has the focus.
                if (openRef.current) return;
                const run = pending.current;
                pending.current = null;
                // A click elsewhere already chose where the focus goes.
                const { activeElement } = document;
                if (!activeElement || activeElement === document.body) restoreEditTarget(target);
                run?.();
                onClosed?.();
              }}
            >
              {menu.groups.map((group, index) => (
                <Menubar.Group key={group[0].label}>
                  {index > 0 && (
                    <Menubar.Separator
                      data-slot="dropdown-menu-separator"
                      className="mx-1 my-1 h-px bg-border/50"
                    />
                  )}
                  {group.map((item) => {
                    const { disabled, shortcut, run } = describe(item);
                    return (
                      <Menubar.Item
                        key={item.label}
                        disabled={disabled}
                        data-slot="dropdown-menu-item"
                        onSelect={() => {
                          pending.current = run;
                        }}
                        className="flex h-[calc(26px*var(--ui-space-scale,1))] cursor-default select-none items-center justify-between gap-6 rounded-md px-3 text-ui-13 outline-hidden focus:bg-accent focus:text-accent-foreground data-[disabled]:pointer-events-none data-[disabled]:opacity-50"
                      >
                        <span className="truncate">{t(item.label)}</span>
                        {shortcut && (
                          <span className="shrink-0 text-muted-foreground">{shortcut}</span>
                        )}
                      </Menubar.Item>
                    );
                  })}
                </Menubar.Group>
              ))}
            </Menubar.Content>
          </Menubar.Portal>
        </Menubar.Menu>
      ))}
    </Menubar.Root>
  );
}
