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
  | "characters"
  | "assistants";

// Default order; Settings > Chat lets the user reorder it.
export const PLUS_MENU_ORDER: PlusMenuItemId[] = [
  "deepResearch",
  "chatWithFiles",
  "browserUse",
  "mcp",
  "computerUse",
  "skills",
  "memory",
  "enhancePrompt",
  "savedPrompts",
  "compareChat",
  "projects",
  "characters",
  "assistants",
  "exportChat",
];

const DEFAULT_PINS: Record<PlusMenuItemId, boolean> = {
  deepResearch: true,
  chatWithFiles: true,
  browserUse: true,
  computerUse: false,
  mcp: true,
  skills: true,
  memory: false,
  projects: false,
  enhancePrompt: false,
  savedPrompts: false,
  compareChat: false,
  exportChat: false,
  characters: false,
  assistants: false,
};

export function plusMenuAtDefaults(
  pins: Record<PlusMenuItemId, boolean>,
  order: readonly PlusMenuItemId[],
): boolean {
  return (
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
const V1_PINS: Partial<Record<PlusMenuItemId, boolean>> = { ...DEFAULT_PINS, computerUse: true, mcp: false };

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

/** The default layout's generation, saved and synced with the menu so an old account record is upgraded once. */
export const PLUS_MENU_LAYOUT = 2;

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

/** `ids` with `fixed` put back at its index in `saved`: an item the list doesn't move (Deep research)
 *  still orders the More submenu when switched off, so a move of another item must not shift it. */
export function keepSavedSlot(
  ids: readonly PlusMenuItemId[],
  saved: readonly PlusMenuItemId[],
  fixed: PlusMenuItemId,
): PlusMenuItemId[] {
  const rest = ids.filter((id) => id !== fixed);
  const at = saved.indexOf(fixed);
  const index = at < 0 ? 0 : Math.min(at, rest.length);
  return [...rest.slice(0, index), fixed, ...rest.slice(index)];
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

export interface PlusMenuPrefsState {
  pins: Record<PlusMenuItemId, boolean>;
  setPin: (id: PlusMenuItemId, value: boolean) => void;
  togglePin: (id: PlusMenuItemId) => void;
  order: PlusMenuItemId[];
  setOrder: (order: PlusMenuItemId[]) => void;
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
      resetMenu: () =>
        forcePending("plusMenu", ["pins", "order"], () =>
          set({ pins: { ...DEFAULT_PINS }, order: [...PLUS_MENU_ORDER] }),
        ),
      layout: PLUS_MENU_LAYOUT,
      upgradeSyncedLayout: (remote) => {
        const saved = remote as { layout?: unknown } | null;
        if (typeof saved?.layout === "number" && saved.layout >= PLUS_MENU_LAYOUT) return;
        const { pins, order } = get();
        const next = migrateV1Defaults({ pins, order });
        if (next.pins === pins) return;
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
      version: 2,
      // Saved pins hold every default, so older installs would keep the old layout without this.
      migrate: (persisted, version) => {
        let saved = (persisted ?? {}) as Partial<PlusMenuPrefsState>;
        if (version < 1 && saved.pins) saved = { ...saved, pins: { ...saved.pins, mcp: false } };
        if (version < 2) saved = { ...migrateV1Defaults(saved), layout: PLUS_MENU_LAYOUT };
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
          layout: typeof saved?.layout === "number" ? saved.layout : current.layout,
          pinnedPromptIds: saved?.pinnedPromptIds ?? [],
          pinnedListIds: saved?.pinnedListIds ?? [],
        };
      },
    },
  ),
);

syncAcrossWindows(usePlusMenuPrefsStore);
