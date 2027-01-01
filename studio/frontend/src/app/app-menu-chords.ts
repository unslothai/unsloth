// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  formatBindingValue,
  formatBindingValueLabel,
  parseBinding,
  SHORTCUT_SLOTS,
  type ShortcutId,
} from "@/features/settings/lib/keyboard-shortcuts";
import {
  resolveBinding,
  shortcutOwningBinding,
} from "@/features/settings/stores/keyboard-shortcuts-store";
import type { HelpAction } from "@/components/help-actions";
import type { SettingsTab } from "@/features/settings";

export type SettingsMenuAction = `settings-${SettingsTab}`;

/** Keep in step with src-tauri/src/app_menu.rs. */
export type AppMenuAction =
  | HelpAction
  | SettingsMenuAction
  | "new-chat"
  | "new-temporary-chat"
  | "new-project"
  | "open-folder"
  | "open-settings"
  | "check-for-updates"
  | "log-out"
  | "toggle-sidebar"
  | "toggle-side-panel"
  | "new-browser-tab"
  | "find"
  | "previous-chat"
  | "next-chat"
  | "back"
  | "forward"
  | "zoom-in"
  | "zoom-out"
  | "actual-size"
  | "go-chat"
  | "go-projects"
  | "go-library"
  | "go-hub"
  | "go-train"
  | "go-recipes"
  | "go-images"
  | "go-video"
  | "go-audio"
  | "go-export";

/** Keep in step with src-tauri/src/app_menu.rs. */
export const MENU_CHORDS: Partial<
  Record<AppMenuAction, { shortcut?: ShortcutId; chord?: string }>
> = {
  "new-chat": { shortcut: "newChat", chord: "Mod+KeyN" },
  "new-temporary-chat": { shortcut: "newTemporaryChat", chord: "Mod+Shift+KeyN" },
  "new-project": {},
  "open-folder": { chord: "Mod+KeyO" },
  "open-settings": { shortcut: "openSettings", chord: "Mod+Comma" },
  "check-for-updates": {},
  "log-out": { shortcut: "logOut" },
  "toggle-sidebar": { shortcut: "toggleSidebar", chord: "Mod+KeyB" },
  "toggle-side-panel": { shortcut: "toggleSidePanel", chord: "Ctrl+Alt+KeyB" },
  "new-browser-tab": { shortcut: "newBrowserTab", chord: "Mod+Shift+KeyB" },
  "find": { shortcut: "findInPage", chord: "Mod+KeyF" },
  "previous-chat": { shortcut: "previousChat", chord: "Mod+Shift+BracketLeft" },
  "next-chat": { shortcut: "nextChat", chord: "Mod+Shift+BracketRight" },
  "back": { chord: "Mod+BracketLeft" },
  "forward": { chord: "Mod+BracketRight" },
  "zoom-in": { chord: "Mod+Equal" },
  "zoom-out": { chord: "Mod+Minus" },
  "actual-size": { chord: "Mod+Digit0" },
  "go-chat": { shortcut: "switchToChat", chord: "Ctrl+Digit1" },
  "go-projects": { shortcut: "switchToProjects", chord: "Ctrl+Digit2" },
  "go-library": {},
  "go-hub": { shortcut: "switchToHub", chord: "Ctrl+Digit3" },
  "go-train": { shortcut: "switchToTrain", chord: "Ctrl+Digit4" },
  "go-recipes": { shortcut: "switchToRecipes", chord: "Ctrl+Digit5" },
  "go-images": { shortcut: "switchToImages", chord: "Ctrl+Digit6" },
  "go-video": { shortcut: "switchToVideo", chord: "Ctrl+Digit7" },
  "go-audio": { shortcut: "switchToAudio", chord: "Ctrl+Digit8" },
  "go-export": { shortcut: "switchToExport", chord: "Ctrl+Digit9" },
  "help-documentation": {},
  "help-keyboard-shortcuts": { shortcut: "openKeyboardShortcuts", chord: "Mod+Slash" },
  "help-whats-new": {},
  "help-troubleshooting": {},
  "help-system-status": {},
  "help-send-feedback": {},
};

/** Native menu chords; a duplicate silently loses one item. */
export const NATIVE_MENU_CHORDS: ReadonlySet<string> = new Set([
  "Mod+KeyQ",
  "Mod+KeyW",
  "Mod+KeyM",
  "Mod+KeyH",
  "Mod+Alt+KeyH",
  "Mod+KeyZ",
  "Mod+Shift+KeyZ",
  "Mod+KeyX",
  "Mod+KeyC",
  "Mod+KeyV",
  "Mod+KeyA",
  "Mod+Ctrl+KeyF",
]);

/** A bare key would steal text typing. */
function toAccelerator(value: string | null): string | null {
  const binding = parseBinding(value);
  if (!binding || !(binding.mod || binding.ctrl)) return null;
  if (NATIVE_MENU_CHORDS.has(formatBindingValue(binding))) return null;
  return [
    binding.mod && "CmdOrCtrl",
    binding.ctrl && "Ctrl",
    binding.alt && "Alt",
    binding.shift && "Shift",
    binding.code,
  ]
    .filter(Boolean)
    .join("+");
}

type Overrides = Parameters<typeof resolveBinding>[0];

/** The chord to show: the menu's own if it still runs the action, else the first `usable` one that does. */
function shownBinding(
  overrides: Overrides,
  { shortcut, chord }: { shortcut?: ShortcutId; chord?: string },
  usable: (value: string) => boolean,
): string | null {
  if (!shortcut) return chord && !shortcutOwningBinding(overrides, chord) ? chord : null;
  const owned = SHORTCUT_SLOTS.map((slot) => resolveBinding(overrides, shortcut, slot)).filter(
    (value): value is string =>
      value !== null && shortcutOwningBinding(overrides, value) === shortcut,
  );
  return chord && owned.includes(chord) ? chord : (owned.find(usable) ?? null);
}

const menuActions = Object.keys(MENU_CHORDS) as AppMenuAction[];

export function menuAccelerators(
  overrides: Overrides,
): Partial<Record<AppMenuAction, string | null>> {
  return Object.fromEntries(
    menuActions.map((action) => [
      action,
      toAccelerator(
        shownBinding(overrides, MENU_CHORDS[action] ?? {}, (value) => toAccelerator(value) !== null),
      ),
    ]),
  );
}

/** What the title bar menus print beside each action. */
export function menuShortcutLabels(
  overrides: Overrides,
): Partial<Record<AppMenuAction, string | null>> {
  return Object.fromEntries(
    menuActions.map((action) => [
      action,
      formatBindingValueLabel(shownBinding(overrides, MENU_CHORDS[action] ?? {}, () => true)),
    ]),
  );
}
