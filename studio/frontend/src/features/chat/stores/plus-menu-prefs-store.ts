// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../../lib/sync-across-windows.ts";
import { forcePending } from "../../settings/lib/client-prefs-pending.ts";

// Core items and the "More" overflow are always shown and intentionally not listed here.
export type PlusMenuItemId =
  | "deepResearch"
  | "chatWithFiles"
  | "browserUse"
  | "computerUse"
  | "mcp"
  | "skills"
  | "memory"
  | "enhancePrompt"
  | "savedPrompts"
  | "compareChat"
  | "exportChat"
  | "projects"
  | "characters";

// Default order; Settings > Chat lets the user reorder it.
export const PLUS_MENU_ORDER: PlusMenuItemId[] = [
  "chatWithFiles",
  "skills",
  "browserUse",
  "mcp",
  "deepResearch",
  "computerUse",
  "memory",
  "projects",
  "enhancePrompt",
  "savedPrompts",
  "compareChat",
  "exportChat",
  "characters",
];

// A pin is whether the item shows in the + menu at all; every item shows until switched off.
const DEFAULT_PINS: Record<PlusMenuItemId, boolean> = {
  deepResearch: true,
  chatWithFiles: true,
  browserUse: true,
  computerUse: true,
  mcp: true,
  skills: true,
  memory: true,
  projects: true,
  enhancePrompt: true,
  savedPrompts: true,
  compareChat: true,
  exportChat: true,
  characters: true,
};

export function plusMenuAtDefaults(
  pins: Record<PlusMenuItemId, boolean>,
  order: readonly PlusMenuItemId[],
  look: { showDescriptions?: boolean; widthPercent?: number } = {},
): boolean {
  return (
    look.showDescriptions !== false &&
    (look.widthPercent ?? PLUS_MENU_WIDTH.default) === PLUS_MENU_WIDTH.default &&
    order.length === PLUS_MENU_ORDER.length &&
    order.every((id, index) => id === PLUS_MENU_ORDER[index]) &&
    PLUS_MENU_ORDER.every((id) => pins[id] === DEFAULT_PINS[id])
  );
}

export const PLUS_MENU_PINS_STORAGE_KEY = "unsloth_plus_menu_pins";

// The v1 defaults: a menu still exactly on them moves to the current ones, a customized one stays.
const V1_ORDER: PlusMenuItemId[] = [
  "deepResearch", "chatWithFiles", "browserUse", "computerUse", "mcp", "skills", "memory",
  "enhancePrompt", "savedPrompts", "compareChat", "exportChat", "projects", "characters",
];
const V1_PINS: Partial<Record<PlusMenuItemId, boolean>> = {
  deepResearch: true, chatWithFiles: true, browserUse: true, computerUse: true, mcp: false, skills: true,
  memory: false, projects: false, enhancePrompt: false, savedPrompts: false, compareChat: false,
  exportChat: false, characters: false,
};

// The v2 order (MCP up front, Computer use under More): an order still on it moves to the panel's.
const V2_ORDER: PlusMenuItemId[] = [
  "deepResearch", "chatWithFiles", "browserUse", "mcp", "computerUse", "skills", "memory",
  "enhancePrompt", "savedPrompts", "compareChat", "projects", "characters", "exportChat",
];

/** Saved v1 prefs, moved to the current defaults when the user never changed them. */
export function migrateV1Defaults<T extends { pins?: Partial<Record<string, boolean>>; order?: unknown }>(saved: T): T {
  const pins = saved.pins ?? {};
  const untouchedPins = Object.entries(V1_PINS).every(([id, on]) => (pins[id] ?? on) === on);
  const order = Array.isArray(saved.order) ? saved.order.filter((id) => V1_ORDER.includes(id)) : null;
  const untouchedOrder = order === null || order.every((id, i) => id === V1_ORDER.filter((v) => order.includes(v))[i]);
  // Either one customized keeps the whole layout as the user left it.
  if (!untouchedPins || !untouchedOrder) return saved;
  return { ...saved, pins: { ...pins, computerUse: false, mcp: true }, order: [...PLUS_MENU_ORDER] };
}

/** Saved v2 prefs: an order still on the v2 default takes the panel's; a reordered one stays. The
 *  panel lists every item, so pins no longer place anything and are left as saved. */
export function migrateV2Order<T extends { order?: unknown }>(saved: T): T {
  if (!Array.isArray(saved.order)) return saved;
  const order = saved.order.filter((id) => V2_ORDER.includes(id));
  const expected = V2_ORDER.filter((id) => order.includes(id));
  if (!order.every((id, i) => id === expected[i])) return saved;
  return { ...saved, order: [...PLUS_MENU_ORDER] };
}

/** Saved v3 pins placed items in "More" (off) or on top (on); they now hide an item, so all turn on. */
export function migrateV3Pins<T extends { pins?: Partial<Record<string, boolean>> }>(saved: T): T {
  if (!saved.pins || Object.values(saved.pins).every((on) => on !== false)) return saved;
  return { ...saved, pins: { ...DEFAULT_PINS } };
}

/** Every older layout, oldest first. */
export function migrateLayoutDefaults<T extends { pins?: Partial<Record<string, boolean>>; order?: unknown }>(
  saved: T,
): T {
  return migrateV3Pins(migrateV2Order(migrateV1Defaults(saved)));
}

/** The default layout's generation, saved and synced with the menu so an old account record is upgraded once. */
export const PLUS_MENU_LAYOUT = 4;

/** Drops unknown ids; ids missing from an older save go after their default predecessor. */
export function normalizePlusMenuOrder(saved: unknown): PlusMenuItemId[] {
  const known = new Set<string>(PLUS_MENU_ORDER);
  const order: PlusMenuItemId[] = [];
  if (Array.isArray(saved)) {
    for (const id of saved) {
      if (typeof id === "string" && known.has(id) && !order.includes(id as PlusMenuItemId)) {
        order.push(id as PlusMenuItemId);
      }
    }
  }
  PLUS_MENU_ORDER.forEach((id, index) => {
    if (order.includes(id)) return;
    const before = PLUS_MENU_ORDER.slice(0, index).reverse().find((prev) => order.includes(prev));
    order.splice(before ? order.indexOf(before) + 1 : 0, 0, id);
  });
  return order;
}

/** `order` with one section's items rearranged to `next`, every other item left where it was. */
export function reorderPlusSection(
  order: readonly PlusMenuItemId[],
  next: readonly PlusMenuItemId[],
): PlusMenuItemId[] {
  const moved = new Set(next);
  let at = 0;
  return order.map((id) => (moved.has(id) ? next[at++] : id));
}

export function splitPlusMenuItems(
  order: readonly PlusMenuItemId[],
  pins: Record<PlusMenuItemId, boolean>,
): { pinned: PlusMenuItemId[]; overflow: PlusMenuItemId[] } {
  return {
    pinned: order.filter((id) => pins[id]),
    overflow: order.filter((id) => !pins[id]),
  };
}

const TOOL_ITEMS = new Set<PlusMenuItemId>([
  "deepResearch",
  "chatWithFiles",
  "browserUse",
  "computerUse",
  "mcp",
  "skills",
  "memory",
]);

const ADD_ITEMS = new Set<PlusMenuItemId>(["projects"]);

/** Every item, in the Add, Tools or Chat section by kind, in the Settings order. Nothing hides
 *  under More any more, so the Settings switches no longer move items. `projectsLast` (anywhere
 *  but a new chat) drops Projects to the very bottom: it only starts chats. */
export function sectionPlusItems(
  order: readonly PlusMenuItemId[],
  { projectsLast = false, flat = false }: { projectsLast?: boolean; flat?: boolean } = {},
): {
  add: PlusMenuItemId[];
  tools: PlusMenuItemId[];
  chat: PlusMenuItemId[];
} {
  // A custom order is one list, exactly as arranged: no sections to sort it back into.
  if (flat) return { add: [], tools: [], chat: [...order] };
  const isAdd = (id: PlusMenuItemId) => ADD_ITEMS.has(id) && !(projectsLast && id === "projects");
  const chat = order.filter((id) => !TOOL_ITEMS.has(id) && !ADD_ITEMS.has(id));
  return {
    add: order.filter(isAdd),
    tools: order.filter((id) => TOOL_ITEMS.has(id)),
    chat: projectsLast && order.includes("projects") ? [...chat, "projects"] : chat,
  };
}

/** The user has arranged the menu themselves: it then shows as one list, without section headings. */
export function plusOrderCustomized(order: readonly PlusMenuItemId[]): boolean {
  return order.length !== PLUS_MENU_ORDER.length || order.some((id, index) => id !== PLUS_MENU_ORDER[index]);
}

/** The panel's width as a share of the composer's; under 40% the rows' labels no longer fit. */
export const PLUS_MENU_WIDTH = { min: 40, max: 100, default: 100 } as const;

export function clampPlusMenuWidth(value: unknown): number {
  const n = typeof value === "number" && Number.isFinite(value) ? Math.round(value) : PLUS_MENU_WIDTH.default;
  return Math.min(PLUS_MENU_WIDTH.max, Math.max(PLUS_MENU_WIDTH.min, n));
}

export interface PlusMenuPrefsState {
  pins: Record<PlusMenuItemId, boolean>;
  setPin: (id: PlusMenuItemId, value: boolean) => void;
  togglePin: (id: PlusMenuItemId) => void;
  order: PlusMenuItemId[];
  setOrder: (order: PlusMenuItemId[]) => void;
  /** The short line after each item's name. */
  showDescriptions: boolean;
  setShowDescriptions: (on: boolean) => void;
  /** Percent of the composer's width, 40 to 100. */
  widthPercent: number;
  setWidthPercent: (percent: number) => void;
  /** Default order and pins; saved prompt and list pins are kept. */
  resetMenu: () => void;
  layout: number;
  /** After an account record loads: one saved before this layout moves to it, unless customized. */
  upgradeSyncedLayout: (remote: unknown) => void;
  // Prompt ids pinned to the submenu; kept client-side since prompts use stable server ids.
  pinnedPromptIds: string[];
  togglePinnedPrompt: (id: string) => void;
  pinnedListIds: string[];
  togglePinnedList: (id: string) => void;
}

export const usePlusMenuPrefsStore = create<PlusMenuPrefsState>()(
  persist(
    (set, get) => ({
      pins: { ...DEFAULT_PINS },
      setPin: (id, value) =>
        set((state) => ({ pins: { ...state.pins, [id]: value } })),
      togglePin: (id) =>
        set((state) => ({ pins: { ...state.pins, [id]: !state.pins[id] } })),
      order: [...PLUS_MENU_ORDER],
      setOrder: (order) => set({ order: normalizePlusMenuOrder(order) }),
      showDescriptions: true,
      setShowDescriptions: (on) => set({ showDescriptions: on }),
      widthPercent: PLUS_MENU_WIDTH.default,
      setWidthPercent: (percent) => set({ widthPercent: clampPlusMenuWidth(percent) }),
      resetMenu: () =>
        forcePending("plusMenu", ["pins", "order", "showDescriptions", "widthPercent"], () =>
          set({
            pins: { ...DEFAULT_PINS },
            order: [...PLUS_MENU_ORDER],
            showDescriptions: true,
            widthPercent: PLUS_MENU_WIDTH.default,
          }),
        ),
      layout: PLUS_MENU_LAYOUT,
      upgradeSyncedLayout: (remote) => {
        const saved = remote as { layout?: unknown } | null;
        if (typeof saved?.layout === "number" && saved.layout >= PLUS_MENU_LAYOUT) return;
        const { pins, order } = get();
        const next = migrateLayoutDefaults({ pins, order });
        if (next.pins === pins && next.order === order) return;
        // Forced: the new stamp may already be here, and the account must get it with the layout.
        forcePending("plusMenu", ["pins", "order", "layout"], () =>
          set({
            pins: { ...DEFAULT_PINS, ...next.pins },
            order: normalizePlusMenuOrder(next.order),
            layout: PLUS_MENU_LAYOUT,
          }),
        );
      },
      pinnedPromptIds: [],
      togglePinnedPrompt: (id) =>
        set((state) => ({
          pinnedPromptIds: state.pinnedPromptIds.includes(id)
            ? state.pinnedPromptIds.filter((x) => x !== id)
            : [...state.pinnedPromptIds, id],
        })),
      pinnedListIds: [],
      togglePinnedList: (id) =>
        set((state) => ({
          pinnedListIds: state.pinnedListIds.includes(id)
            ? state.pinnedListIds.filter((x) => x !== id)
            : [...state.pinnedListIds, id],
        })),
    }),
    {
      name: PLUS_MENU_PINS_STORAGE_KEY,
      version: 4,
      // Saved pins hold every default, so older installs would keep the old layout without this.
      migrate: (persisted, version) => {
        let saved = (persisted ?? {}) as Partial<PlusMenuPrefsState>;
        if (version < 1 && saved.pins) saved = { ...saved, pins: { ...saved.pins, mcp: false } };
        if (version < 4) saved = { ...migrateLayoutDefaults(saved), layout: PLUS_MENU_LAYOUT };
        return saved;
      },
      // Backfills ids added in a later release so older persisted state resolves every item; a
      // retired id survives the spread but is inert since PLUS_MENU_ORDER no longer names it.
      merge: (persisted, current) => {
        const saved = persisted as Partial<PlusMenuPrefsState> | undefined;
        return {
          ...current,
          pins: { ...DEFAULT_PINS, ...(saved?.pins ?? {}) },
          order: normalizePlusMenuOrder(saved?.order),
          showDescriptions: typeof saved?.showDescriptions === "boolean" ? saved.showDescriptions : true,
          widthPercent: clampPlusMenuWidth(saved?.widthPercent),
          layout: typeof saved?.layout === "number" ? saved.layout : current.layout,
          pinnedPromptIds: saved?.pinnedPromptIds ?? [],
          pinnedListIds: saved?.pinnedListIds ?? [],
        };
      },
    },
  ),
);

syncAcrossWindows(usePlusMenuPrefsStore);
