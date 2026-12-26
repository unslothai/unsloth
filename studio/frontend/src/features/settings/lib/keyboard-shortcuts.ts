// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TranslationKey } from "@/i18n";

/** A new id needs a SHORTCUT_DEFS entry, 2 i18n keys in 12 locales, a settings-search.ts label and useShortcut. */
export type ShortcutId =
  | "newChat"
  | "newTemporaryChat"
  | "archiveChat"
  | "newStandaloneChat"
  | "markChatUnread"
  | "togglePinChat"
  | "selectAllChats"
  | "clearChatSelection"
  | "deleteSelectedChats"
  | "nextRecentlyViewedChat"
  | "nextChat"
  | "nextChatNeedingAttention"
  | "previousRecentlyViewedChat"
  | "previousChat"
  | "goToRecentChat1"
  | "goToRecentChat2"
  | "goToRecentChat3"
  | "goToRecentChat4"
  | "goToRecentChat5"
  | "goToRecentChat6"
  | "switchToChat"
  | "switchToProjects"
  | "switchToHub"
  | "switchToTrain"
  | "switchToRecipes"
  | "switchToImages"
  | "switchToVideo"
  | "switchToAudio"
  | "switchToExport"
  | "findInPage"
  | "newBrowserTab"
  | "reopenBrowserTab"
  | "toggleBrowserFullView"
  | "toggleEditorPreview"
  | "openSidePanelPlan"
  | "openSidePanelActivity"
  | "openSidePanelFiles"
  | "openSidePanelChanges"
  | "openSidePanelSideChat"
  | "toggleSidePanel"
  | "toggleApiMonitor"
  | "toggleSidebar"
  | "openMcpServers"
  | "openChatFiles"
  | "clearAllUnreads"
  | "logOut"
  | "openSettings"
  | "approveToolRequest"
  | "declineToolRequest"
  | "attachFiles"
  | "openComposerMenu"
  | "cycleReasoningEffort"
  | "decreaseReasoningEffort"
  | "increaseReasoningEffort"
  | "openModelPicker"
  | "openProjectPicker"
  | "startDictation"
  | "readLastReplyAloud"
  | "toggleAutoReadAloud"
  | "sendMessage"
  | "queueMessage"
  | "steerMessage"
  | "stopGeneration"
  | "copyChatAsMarkdown"
  | "copySessionId"
  | "forkChat"
  | "openCommandPalette"
  | "searchChats"
  | "renameChat"
  | "openKeyboardShortcuts";

export type ShortcutSlot = "primary" | "alternate";

export const SHORTCUT_SLOTS: ShortcutSlot[] = ["primary", "alternate"];

export interface ShortcutDef {
  id: ShortcutId;
  labelKey: TranslationKey;
  descriptionKey: TranslationKey;
  defaultBinding: string | null;
  defaultAlternateBinding?: string | null;
  /** Off macOS a ⌃ default is unreachable. */
  nonMacDefaultBinding?: string | null;
  nonMacDefaultAlternateBinding?: string | null;
  allowBareKey?: boolean;
  webOnly?: boolean;
}

export interface ShortcutBinding {
  code: string;
  mod: boolean;
  ctrl: boolean;
  shift: boolean;
  alt: boolean;
}

function def(
  id: ShortcutId,
  defaultBinding: string | null,
  extra: Omit<
    ShortcutDef,
    "id" | "labelKey" | "descriptionKey" | "defaultBinding"
  > = {},
): ShortcutDef {
  return {
    id,
    labelKey:
      `settings.keyboardShortcuts.actions.${id}.label` as TranslationKey,
    descriptionKey:
      `settings.keyboardShortcuts.actions.${id}.description` as TranslationKey,
    defaultBinding,
    ...extra,
  };
}

const RECENT_SLOT_DEFS: ShortcutDef[] = Array.from({ length: 6 }, (_, i) =>
  def(`goToRecentChat${i + 1}` as ShortcutId, `Mod+Alt+Digit${i + 1}`),
);

const WORKSPACE_IDS = [
  "switchToChat",
  "switchToProjects",
  "switchToHub",
  "switchToTrain",
  "switchToRecipes",
  "switchToImages",
  "switchToVideo",
  "switchToAudio",
  "switchToExport",
] as const;

const WORKSPACE_DEFS: ShortcutDef[] = WORKSPACE_IDS.map((id, i) =>
  def(id, `Ctrl+Digit${i + 1}`, {
    nonMacDefaultBinding: `Mod+Shift+Digit${i + 1}`,
  }),
);

/** Order decides who owns a doubly claimed chord. */
export const SHORTCUT_DEFS: ShortcutDef[] = [
  // Browsers can't cancel ⌘N and ⇧⌘O already shipped, so ⌘N is the desktop alternate.
  def("newChat", "Mod+Shift+KeyO", { defaultAlternateBinding: "Mod+KeyN" }),
  def("newTemporaryChat", "Mod+Shift+KeyN"),
  def("archiveChat", "Mod+Alt+KeyE"),
  def("newStandaloneChat", "Mod+Alt+KeyO"),
  def("markChatUnread", "Mod+Shift+KeyU", {
    nonMacDefaultBinding: "Mod+Alt+KeyU",
  }),
  def("togglePinChat", "Ctrl+Shift+KeyP", {
    nonMacDefaultBinding: "Mod+Alt+KeyP",
  }),
  def("selectAllChats", "Mod+Alt+KeyS"),
  // No default: the sidebar's listener clears on Escape; a bare Escape binding here declines a tool call.
  def("clearChatSelection", null),
  // No chord may delete chats, on purpose.
  def("deleteSelectedChats", null),
  def("nextRecentlyViewedChat", "Ctrl+Tab", {
    nonMacDefaultBinding: "Mod+Tab",
  }),
  def("nextChat", "Mod+Shift+BracketRight"),
  def("nextChatNeedingAttention", "Mod+Alt+KeyA"),
  def("previousRecentlyViewedChat", "Ctrl+Shift+Tab", {
    nonMacDefaultBinding: "Mod+Shift+Tab",
  }),
  def("previousChat", "Mod+Shift+BracketLeft"),
  ...RECENT_SLOT_DEFS,

  ...WORKSPACE_DEFS,

  // Deliberately overrides browser find, which cannot reach unmounted messages.
  def("findInPage", "Mod+KeyF"),
  def("newBrowserTab", "Mod+Shift+KeyB"),
  def("reopenBrowserTab", "Mod+Shift+KeyT"),
  def("toggleBrowserFullView", "Mod+Shift+KeyF"),
  def("toggleEditorPreview", "Mod+Shift+KeyE"),
  // Elsewhere Ctrl+Alt is AltGr.
  def("openSidePanelPlan", "Ctrl+Alt+KeyP", { nonMacDefaultBinding: null }),
  def("openSidePanelActivity", "Ctrl+Alt+KeyA", { nonMacDefaultBinding: null }),
  def("openSidePanelFiles", "Ctrl+Alt+KeyF", { nonMacDefaultBinding: null }),
  def("openSidePanelChanges", "Ctrl+Alt+KeyC", { nonMacDefaultBinding: null }),
  def("openSidePanelSideChat", "Ctrl+Alt+KeyS", { nonMacDefaultBinding: null }),
  def("toggleSidePanel", "Ctrl+Alt+KeyB", { nonMacDefaultBinding: "Mod+Alt+KeyB" }),
  def("toggleApiMonitor", "Ctrl+Shift+KeyU", {
    nonMacDefaultBinding: "Mod+Alt+Shift+KeyM",
  }),
  def("toggleSidebar", "Mod+KeyB"),
  def("openMcpServers", null),
  def("openChatFiles", "Ctrl+Shift+KeyL", {
    nonMacDefaultBinding: "Mod+Alt+KeyL",
  }),
  def("clearAllUnreads", "Shift+Escape", {
    nonMacDefaultBinding: "Mod+Alt+Shift+KeyU",
  }),
  def("logOut", null),
  def("openSettings", "Mod+Comma"),
  def("approveToolRequest", "Enter", { allowBareKey: true }),
  def("declineToolRequest", "Escape", { allowBareKey: true }),

  def("attachFiles", "Mod+KeyU"),
  def("openComposerMenu", "Mod+Shift+Period"),
  def("cycleReasoningEffort", null),
  def("decreaseReasoningEffort", null),
  def("increaseReasoningEffort", null),
  def("openModelPicker", "Ctrl+Shift+KeyM", {
    nonMacDefaultBinding: "Mod+Alt+KeyM",
  }),
  def("openProjectPicker", "Mod+Alt+Shift+KeyO"),
  def("startDictation", "Ctrl+Shift+KeyD", {
    nonMacDefaultBinding: "Mod+Alt+KeyV",
  }),
  def("readLastReplyAloud", null),
  def("toggleAutoReadAloud", null),
  def("sendMessage", null),
  def("queueMessage", null),
  def("steerMessage", null),
  def("stopGeneration", "Mod+Period"),

  def("copyChatAsMarkdown", null),
  def("copySessionId", "Ctrl+Shift+KeyC", {
    nonMacDefaultBinding: "Mod+Alt+KeyC",
  }),
  def("forkChat", null),
  def("openCommandPalette", "Mod+KeyP"),
  def("searchChats", "Mod+KeyK"),
  def("renameChat", "Mod+Alt+KeyR"),
  def("openKeyboardShortcuts", "Mod+Slash"),
];

export type ShortcutGroupId = "chat" | "voice" | "navigation" | "browsers" | "other";

export interface ShortcutGroup {
  id: ShortcutGroupId;
  labelKey: TranslationKey;
  ids: ShortcutId[];
}

function group(id: ShortcutGroupId, ids: ShortcutId[]): ShortcutGroup {
  return {
    id,
    labelKey: `settings.keyboardShortcuts.groups.${id}` as TranslationKey,
    ids,
  };
}

export const SHORTCUT_GROUPS: ShortcutGroup[] = [
  group("chat", [
    "sendMessage",
    "newChat",
    "newTemporaryChat",
    "newStandaloneChat",
    "forkChat",
    "queueMessage",
    "steerMessage",
    "stopGeneration",
    "attachFiles",
    "openChatFiles",
    "copyChatAsMarkdown",
    "copySessionId",
    "renameChat",
    "togglePinChat",
    "markChatUnread",
    "clearAllUnreads",
    "archiveChat",
    "deleteSelectedChats",
    "selectAllChats",
    "clearChatSelection",
    "openModelPicker",
    "cycleReasoningEffort",
    "increaseReasoningEffort",
    "decreaseReasoningEffort",
    "openComposerMenu",
    "openProjectPicker",
    "approveToolRequest",
    "declineToolRequest",
  ]),
  group("voice", ["startDictation", "readLastReplyAloud", "toggleAutoReadAloud"]),
  group("navigation", [
    "toggleSidebar",
    "openCommandPalette",
    "searchChats",
    "findInPage",
    "nextChat",
    "previousChat",
    "nextChatNeedingAttention",
    "nextRecentlyViewedChat",
    "previousRecentlyViewedChat",
    ...RECENT_SLOT_DEFS.map((d) => d.id),
    ...WORKSPACE_IDS,
  ]),
  group("browsers", [
    "newBrowserTab",
    "reopenBrowserTab",
    "toggleBrowserFullView",
    "toggleEditorPreview",
    "openSidePanelPlan",
    "openSidePanelActivity",
    "openSidePanelFiles",
    "openSidePanelChanges",
    "openSidePanelSideChat",
    "toggleSidePanel",
  ]),
  group("other", [
    "logOut",
    "toggleApiMonitor",
    "openSettings",
    "openKeyboardShortcuts",
    "openMcpServers",
  ]),
];

export const SHORTCUT_DEF_BY_ID: Record<ShortcutId, ShortcutDef> =
  Object.fromEntries(SHORTCUT_DEFS.map((d) => [d.id, d])) as Record<
    ShortcutId,
    ShortcutDef
  >;

const SHORTCUT_IDS = new Set<string>(SHORTCUT_DEFS.map((d) => d.id));

export function isShortcutId(value: unknown): value is ShortcutId {
  return typeof value === "string" && SHORTCUT_IDS.has(value);
}

export function defaultBindingFor(
  def: ShortcutDef,
  slot: ShortcutSlot,
  mac = isMacPlatform(),
): string | null {
  if (slot === "alternate") {
    if (!mac && def.nonMacDefaultAlternateBinding !== undefined) {
      return def.nonMacDefaultAlternateBinding;
    }
    return def.defaultAlternateBinding ?? null;
  }
  if (!mac && def.nonMacDefaultBinding !== undefined) {
    return def.nonMacDefaultBinding;
  }
  return def.defaultBinding;
}

/** Only chords truly lost in browsers; a warning and a test rely on it. */
const BROWSER_RESERVED_VALUES = new Set<string>([
  "Mod+KeyN",
  "Mod+Shift+KeyN",
  "Mod+KeyT",
  "Mod+Shift+KeyT",
  "Mod+KeyW",
  "Mod+Shift+KeyW",
  "Mod+KeyL",
  "Mod+KeyF",
  "Mod+KeyR",
  "Mod+Shift+KeyR",
  "Mod+KeyP",
  "Mod+Shift+KeyP",
  "Mod+Shift+KeyA",
  "Mod+Alt+KeyR",
  "Mod+Tab",
  "Mod+Shift+Tab",
  "Ctrl+Tab",
  "Ctrl+Shift+Tab",
  ...Array.from({ length: 9 }, (_, i) => `Mod+Digit${i + 1}`),
]);

/** macOS only: elsewhere these are unclaimed Ctrl+Alt. */
const MAC_RESERVED_VALUES = new Set<string>([
  "Mod+Alt+KeyU",
  "Mod+Alt+KeyI",
  "Mod+Alt+KeyJ",
  "Mod+Alt+KeyB",
  "Mod+Alt+KeyN",
  "Mod+Alt+KeyF",
  "Mod+Alt+KeyC",
  "Mod+Alt+KeyK",
  "Mod+Alt+KeyP",
  "Mod+Shift+BracketLeft",
  "Mod+Shift+BracketRight",
  "Mod+Alt+ArrowLeft",
  "Mod+Alt+ArrowRight",
  "Mod+Alt+ArrowUp",
  "Mod+Alt+ArrowDown",
]);

const NON_MAC_RESERVED_VALUES = new Set<string>([
  "Shift+Escape",
  "Mod+PageUp",
  "Mod+PageDown",
  "Alt+ArrowLeft",
  "Alt+ArrowRight",
  ...Array.from({ length: 9 }, (_, i) => `Alt+Digit${i + 1}`),
]);

export function isBrowserReservedBinding(
  value: string | null,
  mac = isMacPlatform(),
): boolean {
  if (value === null) return false;
  if (BROWSER_RESERVED_VALUES.has(value)) return true;
  return mac
    ? MAC_RESERVED_VALUES.has(value)
    : NON_MAC_RESERVED_VALUES.has(value);
}

const BROWSER_UNREACHABLE_VALUES = new Set<string>([
  "Mod+KeyN",
  "Mod+Shift+KeyN",
  "Mod+KeyT",
  "Mod+Shift+KeyT",
  "Mod+KeyW",
  "Mod+Shift+KeyW",
  "Mod+Tab",
  "Mod+Shift+Tab",
  "Ctrl+Tab",
  "Ctrl+Shift+Tab",
]);

export function isBrowserUnreachableBinding(
  value: string | null,
  mac = isMacPlatform(),
): boolean {
  if (value === null) return false;
  if (BROWSER_UNREACHABLE_VALUES.has(value)) return true;
  return mac
    ? value === "Mod+Shift+BracketLeft" || value === "Mod+Shift+BracketRight"
    : value === "Mod+PageUp" || value === "Mod+PageDown";
}

/** Bare Enter/Space must not steal a focused control's activation. */
const ACTIVATION_CODES = new Set(["Enter", "NumpadEnter", "Space"]);

const ACTIVATABLE_TAGS = new Set(["BUTTON", "A", "SUMMARY", "SELECT", "OPTION"]);

export function activationBelongsToFocus(
  binding: ShortcutBinding,
  el: { tagName?: string; getAttribute?: (name: string) => string | null } | null,
): boolean {
  if (binding.mod || binding.ctrl || binding.alt || binding.shift) return false;
  if (!ACTIVATION_CODES.has(binding.code)) return false;
  if (!el) return false;
  if (ACTIVATABLE_TAGS.has(el.tagName ?? "")) return true;
  const role = el.getAttribute?.("role") ?? null;
  return role === "button" || role === "link" || role === "menuitem";
}

const MODIFIER_CODES = new Set([
  "MetaLeft",
  "MetaRight",
  "ControlLeft",
  "ControlRight",
  "ShiftLeft",
  "ShiftRight",
  "AltLeft",
  "AltRight",
  "CapsLock",
]);

export function isModifierCode(code: string): boolean {
  return MODIFIER_CODES.has(code);
}

let macPlatform: boolean | null = null;

export function isMacPlatform(): boolean {
  if (macPlatform !== null) return macPlatform;
  if (typeof navigator === "undefined") return false;
  const source = `${navigator.platform ?? ""} ${navigator.userAgent ?? ""}`;
  macPlatform = /mac|iphone|ipad|ipod/i.test(source);
  return macPlatform;
}

/** False while an IME composes (isComposing); keyCode 229 isn't checked, as idle macOS Pinyin sends it. */
export function isModEnter(
  event: {
    key: string;
    metaKey: boolean;
    ctrlKey: boolean;
    isComposing?: boolean;
    nativeEvent?: { isComposing?: boolean };
  },
  mac = isMacPlatform(),
): boolean {
  if (event.key !== "Enter") return false;
  if (event.isComposing || event.nativeEvent?.isComposing) return false;
  return mac
    ? event.metaKey && !event.ctrlKey
    : event.ctrlKey && !event.metaKey;
}

export function modEnterLabel(mac = isMacPlatform()): string {
  return mac ? "⌘↵" : "Ctrl+Enter";
}

export function formatBindingValue(binding: ShortcutBinding): string {
  const parts: string[] = [];
  if (binding.mod) parts.push("Mod");
  if (binding.ctrl) parts.push("Ctrl");
  if (binding.alt) parts.push("Alt");
  if (binding.shift) parts.push("Shift");
  parts.push(binding.code);
  return parts.join("+");
}

export function parseBinding(
  value: string | null | undefined,
): ShortcutBinding | null {
  if (!value) return null;
  const parts = value.split("+").filter(Boolean);
  if (parts.length === 0) return null;
  const code = parts[parts.length - 1];
  if (!code || isModifierCode(code)) return null;
  const binding: ShortcutBinding = {
    code,
    mod: false,
    ctrl: false,
    shift: false,
    alt: false,
  };
  for (const part of parts.slice(0, -1)) {
    switch (part) {
      case "Mod":
        binding.mod = true;
        break;
      case "Ctrl":
        binding.ctrl = true;
        break;
      case "Shift":
        binding.shift = true;
        break;
      case "Alt":
        binding.alt = true;
        break;
      default:
        return null;
    }
  }
  return binding;
}

export function unrecordableModifier(
  event: Parameters<typeof bindingFromEvent>[0],
  mac = isMacPlatform(),
): "meta" | "altGraph" | null {
  if (mac) return null;
  const code = eventCode(event, mac);
  if (!code || isModifierCode(code)) return null;
  if (event.metaKey) return "meta";
  return isAltGraphEvent(event) ? "altGraph" : null;
}

export function bindingFromEvent(
  event: {
    code: string;
    key?: string;
    metaKey: boolean;
    ctrlKey: boolean;
    shiftKey: boolean;
    altKey: boolean;
    getModifierState?: (key: string) => boolean;
  },
  mac = isMacPlatform(),
): ShortcutBinding | null {
  const code = eventCode(event, mac);
  if (!code || isModifierCode(code)) return null;
  // Off macOS, Super+Alt+K would otherwise record as plain Alt+K.
  if (!mac && event.metaKey) return null;
  if (!mac && isAltGraphEvent(event)) return null;
  return {
    code,
    mod: mac ? event.metaKey : event.ctrlKey,
    ctrl: mac ? event.ctrlKey : false,
    shift: event.shiftKey,
    alt: event.altKey,
  };
}

/** AltGr reports Ctrl+Alt; check AltGraph off macOS only, as Option reports it too. */
function isAltGraphEvent(event: {
  getModifierState?: (key: string) => boolean;
}): boolean {
  return event.getModifierState?.("AltGraph") === true;
}

function keyToCode(key: string): string {
  if (!key) return "";
  if (/^[a-z]$/i.test(key)) return `Key${key.toUpperCase()}`;
  if (/^[0-9]$/.test(key)) return `Digit${key}`;
  const punctuation: Record<string, string> = {
    ",": "Comma",
    ".": "Period",
    "/": "Slash",
    ";": "Semicolon",
    "'": "Quote",
    "[": "BracketLeft",
    "]": "BracketRight",
    "\\": "Backslash",
    "-": "Minus",
    "=": "Equal",
    "`": "Backquote",
  };
  return punctuation[key] ?? key;
}

function typedPunctuation(
  event: { code: string; key?: string; altKey: boolean },
  mac: boolean,
): string {
  const key = event.key ?? "";
  if ((mac && event.altKey) || key.length !== 1) return "";
  if (event.code.startsWith("Numpad")) return "";
  const typed = keyToCode(key);
  return typed === key || /^(Key|Digit)/.test(typed) ? "" : typed;
}

/** Prefer the typed Latin letter (Dvorak, #14035), except with macOS Option, which rewrites the key. */
function eventCode(
  event: { code: string; key?: string; altKey: boolean },
  mac: boolean,
): string {
  const code = event.code || keyToCode(event.key ?? "");
  const key = event.key ?? "";
  if ((mac && event.altKey) || key.length !== 1 || code.startsWith("Numpad")) {
    return code;
  }
  if (/^[a-z]$/i.test(key)) return `Key${key.toUpperCase()}`;
  if (/^Key[A-Z]$/.test(code)) return typedPunctuation(event, mac) || code;
  return code;
}

export function matchesBinding(
  binding: ShortcutBinding,
  event: {
    code: string;
    key?: string;
    metaKey: boolean;
    ctrlKey: boolean;
    shiftKey: boolean;
    altKey: boolean;
    getModifierState?: (key: string) => boolean;
  },
  mac = isMacPlatform(),
): boolean {
  // Typed punctuation matches too (Dvorak's / sits on [); it isn't recorded, as German types / with Shift.
  if (
    eventCode(event, mac) !== binding.code &&
    typedPunctuation(event, mac) !== binding.code
  ) {
    return false;
  }
  // Without this, a Ctrl chord stored on a Mac would fire on the bare key off macOS.
  if (!mac && binding.ctrl) return false;
  if (!mac && binding.alt && isAltGraphEvent(event)) return false;
  const modHeld = mac ? event.metaKey : event.ctrlKey;
  const otherModHeld = mac ? event.ctrlKey : event.metaKey;
  if (modHeld !== binding.mod) return false;
  if (mac) {
    if (event.ctrlKey !== binding.ctrl) return false;
  } else if (otherModHeld) {
    return false;
  }
  return event.shiftKey === binding.shift && event.altKey === binding.alt;
}

export function keystrokeMatchesBinding(
  pressed: ShortcutBinding,
  bound: ShortcutBinding,
): boolean {
  if (pressed.code !== bound.code) return false;
  if (pressed.mod && !bound.mod) return false;
  if (pressed.ctrl && !bound.ctrl) return false;
  if (pressed.shift && !bound.shift) return false;
  if (pressed.alt && !bound.alt) return false;
  return true;
}

const NUMPAD_NAMES: Record<string, string> = {
  Add: "+",
  Subtract: "-",
  Multiply: "*",
  Divide: "/",
  Decimal: ".",
  Comma: ",",
  Equal: "=",
  Enter: "Enter",
};

export function formatCode(code: string, mac = isMacPlatform()): string {
  if (code.startsWith("Key") && code.length === 4) return code.slice(3);
  if (code.startsWith("Digit") && code.length === 6) return code.slice(5);
  if (code.startsWith("Numpad")) {
    const rest = code.slice(6);
    return `Num ${NUMPAD_NAMES[rest] ?? rest}`;
  }
  const named: Record<string, string> = {
    Comma: ",",
    Period: ".",
    Slash: "/",
    Semicolon: ";",
    Quote: "'",
    BracketLeft: "[",
    BracketRight: "]",
    Backslash: "\\",
    IntlBackslash: "ISO \\",
    IntlRo: "Ro",
    IntlYen: "¥",
    Minus: "-",
    Equal: "=",
    Backquote: "`",
    Space: "Space",
    Enter: mac ? "↩" : "Enter",
    Escape: "Esc",
    Backspace: mac ? "⌫" : "Backspace",
    Delete: "Del",
    Insert: "Ins",
    Home: "Home",
    End: "End",
    PageUp: "Page Up",
    PageDown: "Page Down",
    Tab: "Tab",
    ArrowUp: "↑",
    ArrowDown: "↓",
    ArrowLeft: "←",
    ArrowRight: "→",
  };
  return named[code] ?? code;
}

export function formatBindingLabel(
  binding: ShortcutBinding,
  mac = isMacPlatform(),
): string {
  const key = formatCode(binding.code, mac);
  if (mac) {
    let out = "";
    if (binding.ctrl) out += "⌃";
    if (binding.alt) out += "⌥";
    if (binding.shift) out += "⇧";
    if (binding.mod) out += "⌘";
    return `${out}${key}`;
  }
  const parts: string[] = [];
  if (binding.mod || binding.ctrl) parts.push("Ctrl");
  if (binding.alt) parts.push("Alt");
  if (binding.shift) parts.push("Shift");
  parts.push(key);
  return parts.join("+");
}

function bindingSearchText(binding: ShortcutBinding, mac: boolean): string {
  const words = [formatBindingLabel(binding, mac)];
  if (binding.mod) words.push(mac ? "⌘ cmd command" : "ctrl control");
  if (binding.ctrl) words.push("⌃ ctrl control");
  if (binding.alt) words.push(mac ? "⌥ opt option alt" : "alt opt option");
  if (binding.shift) words.push("⇧ shift");
  return words.join(" ").toLowerCase();
}

const MODIFIER_GLYPHS = new Set(["⌘", "⌃", "⌥", "⇧"]);

export function bindingMatchesQuery(
  binding: ShortcutBinding,
  query: string,
  mac = isMacPlatform(),
): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return false;
  if (formatBindingLabel(binding, mac).toLowerCase().includes(q)) return true;
  const text = bindingSearchText(binding, mac);
  const key = formatCode(binding.code, mac).toLowerCase();
  const words = q
    .replace(/[⌘⌃⌥⇧]/g, (glyph) => ` ${glyph} `)
    .split(/[\s+]+/)
    .filter(Boolean);
  return (
    words.length > 0 &&
    words.every((word) =>
      word.length === 1 && !MODIFIER_GLYPHS.has(word)
        ? word === key
        : text.includes(word),
    )
  );
}

export function formatBindingValueLabel(
  value: string | null,
  mac = isMacPlatform(),
): string | null {
  const parsed = parseBinding(value);
  return parsed ? formatBindingLabel(parsed, mac) : null;
}

export function isAcceptableBinding(
  binding: ShortcutBinding,
  allowBareKey = false,
): boolean {
  if (binding.mod || binding.ctrl || binding.alt) return true;
  if (binding.code === "Tab") return false;
  if (allowBareKey) return true;
  if (/^F\d{1,2}$/.test(binding.code)) return true;
  // Bare Escape declines tool calls and exits the recorder; with Shift it is free.
  return binding.code === "Escape" && binding.shift;
}
