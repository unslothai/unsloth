// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../../lib/sync-across-windows.ts";
import { forcePending } from "../../settings/lib/client-prefs-pending.ts";

export type PlusMenuItemId =
  | "createImage"
  | "addFiles"
  | "library"
  | "webSearch"
  | "tools"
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
  | "assistants"
  | "connectedApps"
  | "skillList";

export type PlusMenuHeadingId = `heading:${string}`;
export type PlusMenuEntry = PlusMenuItemId | PlusMenuHeadingId;

export const PLUS_MENU_HEADINGS: Record<string, string> = {
  "heading:add": "Add",
  "heading:tools": "Tools",
  "heading:chat": "Chat",
};

export function isPlusMenuHeading(entry: unknown): entry is PlusMenuHeadingId {
  return typeof entry === "string" && entry.startsWith("heading:") && entry.length > 8 && entry.length <= 64;
}

export const PLUS_MENU_HEADING_MAX = 40;

export function plusHeadingLabel(id: PlusMenuHeadingId, labels: Record<string, string>): string {
  return labels[id] || PLUS_MENU_HEADINGS[id] || "Section";
}

const LEGACY_ORDER: PlusMenuItemId[] = [
  "createImage", "chatWithFiles", "skills", "browserUse", "mcp", "deepResearch", "computerUse", "memory",
  "projects", "enhancePrompt", "savedPrompts", "compareChat", "exportChat", "characters", "assistants",
];

const CORE_ITEMS: PlusMenuItemId[] = ["addFiles", "library", "webSearch", "tools"];

export const PLUS_MENU_ORDER: PlusMenuEntry[] = [
  "heading:add",
  "addFiles",
  "library",
  "projects",
  "heading:tools",
  "webSearch",
  "tools",
  "chatWithFiles",
  "skills",
  "browserUse",
  "mcp",
  "createImage",
  "deepResearch",
  "computerUse",
  "heading:chat",
  "enhancePrompt",
  "savedPrompts",
  "memory",
  "characters",
  "assistants",
  "compareChat",
  "exportChat",
  "connectedApps",
  "skillList",
];

// A menu still on the first headed default moves to the current one.
const HEADED_V1_ORDER: PlusMenuEntry[] = [
  "heading:add", "addFiles", "library", "projects",
  "heading:tools", "webSearch", "tools", "createImage", "chatWithFiles", "skills", "browserUse", "mcp",
  "deepResearch", "computerUse", "memory",
  "heading:chat", "enhancePrompt", "savedPrompts", "compareChat", "exportChat", "characters", "assistants",
];

export const PLUS_MENU_ITEMS = PLUS_MENU_ORDER.filter((entry): entry is PlusMenuItemId => !isPlusMenuHeading(entry));

const DEFAULT_PINS: Record<PlusMenuItemId, boolean> = {
  addFiles: true,
  library: true,
  webSearch: true,
  tools: true,
  createImage: true,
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
  assistants: true,
  connectedApps: true,
  skillList: true,
};

export function plusMenuAtDefaults(
  pins: Record<PlusMenuItemId, boolean>,
  order: readonly PlusMenuEntry[],
  look: {
    showDescriptions?: boolean;
    widthPercent?: number;
    headingLabels?: Record<string, string>;
  } = {},
): boolean {
  return (
    look.showDescriptions !== false &&
    Object.keys(look.headingLabels ?? {}).length === 0 &&
    (look.widthPercent ?? PLUS_MENU_WIDTH.default) === PLUS_MENU_WIDTH.default &&
    order.length === PLUS_MENU_ORDER.length &&
    order.every((id, index) => id === PLUS_MENU_ORDER[index]) &&
    PLUS_MENU_ITEMS.every((id) => pins[id] === DEFAULT_PINS[id])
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

export function migrateV2Order<T extends { order?: unknown }>(saved: T): T {
  if (!Array.isArray(saved.order)) return saved;
  const order = saved.order.filter((id) => V2_ORDER.includes(id));
  const expected = V2_ORDER.filter((id) => order.includes(id));
  if (!order.every((id, i) => id === expected[i])) return saved;
  return { ...saved, order: [...PLUS_MENU_ORDER] };
}

export function migrateV3Pins<T extends { pins?: Partial<Record<string, boolean>> }>(saved: T): T {
  if (!saved.pins || Object.values(saved.pins).every((on) => on !== false)) return saved;
  return { ...saved, pins: { ...DEFAULT_PINS } };
}

const V4_ORDER: PlusMenuEntry[] = [
  "heading:add", "addFiles", "library", "projects",
  "heading:tools", "webSearch", "tools", "createImage", "chatWithFiles", "skills", "browserUse", "mcp",
  "deepResearch", "computerUse",
  "heading:chat", "enhancePrompt", "savedPrompts", "memory", "characters", "assistants", "compareChat", "exportChat",
  "connectedApps", "skillList",
];

export function migrateV4Order<T extends { order?: unknown }>(saved: T): T {
  if (!Array.isArray(saved.order)) return saved;
  const order = normalizePlusMenuOrder(saved.order);
  if (order.length !== V4_ORDER.length || !order.every((id, i) => id === V4_ORDER[i])) return saved;
  return { ...saved, order: [...PLUS_MENU_ORDER] };
}

export function migrateLayoutDefaults<T extends { pins?: Partial<Record<string, boolean>>; order?: unknown }>(
  saved: T,
): T {
  return migrateV3Pins(migrateV2Order(migrateV1Defaults(saved)));
}

/** The default layout's generation, saved and synced with the menu so an old account record is upgraded once. */
export const PLUS_MENU_LAYOUT = 5;

/** `entries` without repeats or ids that `defaults` no longer names. */
export function knownMenuEntries<T extends string>(entries: readonly unknown[], defaults: readonly T[]): T[] {
  const kept = entries.filter((entry): entry is T => isPlusMenuHeading(entry) || defaults.includes(entry as T));
  return [...new Set(kept)];
}

/** Items a saved order lacks go in after their default neighbour. */
export function slotMissingItems<T extends string>(order: T[], defaults: readonly T[]): T[] {
  defaults.forEach((id, index) => {
    if (order.includes(id) || isPlusMenuHeading(id)) return;
    const before = defaults.slice(0, index).reverse().find((prev) => order.includes(prev));
    order.splice(before ? order.indexOf(before) + 1 : 0, 0, id);
  });
  return order;
}

/** A removed heading stays removed; an order from before headings keeps its arrangement. */
export function normalizePlusMenuOrder(saved: unknown): PlusMenuEntry[] {
  const known = new Set<string>(PLUS_MENU_ITEMS);
  let entries: unknown[] = Array.isArray(saved) ? saved : [...PLUS_MENU_ORDER];
  const legacy = entries.length > 0 && !entries.some((e) => isPlusMenuHeading(e) || CORE_ITEMS.includes(e as PlusMenuItemId));
  if (legacy) {
    const items = entries.filter((e, i): e is PlusMenuItemId => known.has(e as string) && entries.indexOf(e) === i);
    const untouched = items.every((id, i) => id === LEGACY_ORDER.filter((v) => items.includes(v))[i]);
    // A rearranged pre-heading order was one flat list, and stays one.
    entries = untouched ? [...PLUS_MENU_ORDER] : [...CORE_ITEMS, ...items];
  }
  const order = knownMenuEntries(entries, PLUS_MENU_ORDER);
  const headedV1 = HEADED_V1_ORDER.filter((id) => order.includes(id));
  if (order.length === headedV1.length && order.every((id, i) => id === headedV1[i]) && order.includes("heading:chat")) {
    return [...PLUS_MENU_ORDER];
  }
  return slotMissingItems(order, PLUS_MENU_ORDER);
}

export function reorderPlusSection<T extends string>(order: readonly T[], next: readonly T[]): T[] {
  const moved = new Set(next);
  let at = 0;
  return order.map((id) => (moved.has(id) ? next[at++] : id));
}

export function splitPlusMenuItems(
  order: readonly PlusMenuEntry[],
  pins: Record<PlusMenuItemId, boolean>,
): { pinned: PlusMenuItemId[]; overflow: PlusMenuItemId[] } {
  const items = order.filter((id): id is PlusMenuItemId => !isPlusMenuHeading(id));
  return {
    pinned: items.filter((id) => pins[id]),
    overflow: items.filter((id) => !pins[id]),
  };
}

export interface PlusMenuGroup<T extends string = PlusMenuItemId> {
  heading: PlusMenuHeadingId | null;
  items: T[];
}

/** `projectsLast` (anywhere but a new chat) drops Projects to the bottom. */
export function plusMenuGroups<T extends string = PlusMenuItemId>(
  order: readonly (T | PlusMenuHeadingId)[],
  { projectsLast = false }: { projectsLast?: boolean } = {},
): PlusMenuGroup<T>[] {
  const groups: PlusMenuGroup<T>[] = [{ heading: null, items: [] }];
  const last: T[] = [];
  for (const entry of order) {
    if (isPlusMenuHeading(entry)) groups.push({ heading: entry, items: [] });
    else if (projectsLast && entry === "projects") last.push(entry as T);
    else groups[groups.length - 1].items.push(entry as T);
  }
  groups[groups.length - 1].items.push(...last);
  return groups;
}

export const PLUS_MENU_WIDTH = { min: 40, max: 100, default: 100 } as const;

export function clampPlusMenuWidth(value: unknown): number {
  const n = typeof value === "number" && Number.isFinite(value) ? Math.round(value) : PLUS_MENU_WIDTH.default;
  return Math.min(PLUS_MENU_WIDTH.max, Math.max(PLUS_MENU_WIDTH.min, n));
}

export function normalizeHeadingLabels(saved: unknown): Record<string, string> {
  const labels: Record<string, string> = {};
  if (saved && typeof saved === "object") {
    for (const [id, label] of Object.entries(saved)) {
      if (isPlusMenuHeading(id) && typeof label === "string" && label.trim()) {
        labels[id] = label.trim().slice(0, PLUS_MENU_HEADING_MAX);
      }
    }
  }
  return labels;
}

/** What the menu's settings read and change; the agent's menu keeps its own copy. */
export interface MenuPrefs<T extends string> {
  pins: Record<T, boolean>;
  togglePin(id: T): void;
  order: (T | PlusMenuHeadingId)[];
  setOrder(order: (T | PlusMenuHeadingId)[]): void;
  headingLabels: Record<string, string>;
  renameHeading(id: PlusMenuHeadingId, label: string): void;
  removeHeading(id: PlusMenuHeadingId): void;
  addHeading(): void;
  showDescriptions: boolean;
  setShowDescriptions(on: boolean): void;
  widthPercent: number;
  setWidthPercent(percent: number): void;
}

export function menuPrefsActions<T extends string>(
  set: (change: (state: MenuPrefs<T>) => Partial<MenuPrefs<T>>) => void,
  normalize: (order: unknown) => (T | PlusMenuHeadingId)[],
) {
  return {
    togglePin: (id: T) => set((state) => ({ pins: { ...state.pins, [id]: !state.pins[id] } })),
    setOrder: (order: (T | PlusMenuHeadingId)[]) => set(() => ({ order: normalize(order) })),
    renameHeading: (id: PlusMenuHeadingId, label: string) =>
      set((state) => {
        const next = { ...state.headingLabels };
        const name = label.trim().slice(0, PLUS_MENU_HEADING_MAX);
        if (!name || name === PLUS_MENU_HEADINGS[id]) delete next[id];
        else next[id] = name;
        return { headingLabels: next };
      }),
    removeHeading: (id: PlusMenuHeadingId) =>
      set((state) => {
        const { [id]: _, ...headingLabels } = state.headingLabels;
        return { order: state.order.filter((entry) => entry !== id), headingLabels };
      }),
    addHeading: () =>
      set((state) => {
        const id: PlusMenuHeadingId = `heading:${Date.now().toString(36)}`;
        return { order: [id, ...state.order], headingLabels: { ...state.headingLabels, [id]: "New section" } };
      }),
    setShowDescriptions: (on: boolean) => set(() => ({ showDescriptions: on })),
    setWidthPercent: (percent: number) => set(() => ({ widthPercent: clampPlusMenuWidth(percent) })),
  };
}

export interface PlusMenuPrefsState {
  pins: Record<PlusMenuItemId, boolean>;
  setPin: (id: PlusMenuItemId, value: boolean) => void;
  togglePin: (id: PlusMenuItemId) => void;
  order: PlusMenuEntry[];
  setOrder: (order: PlusMenuEntry[]) => void;
  headingLabels: Record<string, string>;
  renameHeading: (id: PlusMenuHeadingId, label: string) => void;
  removeHeading: (id: PlusMenuHeadingId) => void;
  addHeading: () => void;
  showDescriptions: boolean;
  setShowDescriptions: (on: boolean) => void;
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
  /** Connected app server ids, most recently used first. */
  recentConnectorIds: string[];
  /** MCP examples this account has turned on, most recent first. */
  usedMcpExamples: string[];
}

const RECENT_CONNECTORS_MAX = 30;

export const usePlusMenuPrefsStore = create<PlusMenuPrefsState>()(
  persist(
    (set, get) => ({
      pins: { ...DEFAULT_PINS },
      setPin: (id, value) =>
        set((state) => ({ pins: { ...state.pins, [id]: value } })),
      ...menuPrefsActions<PlusMenuItemId>(set, normalizePlusMenuOrder),
      order: [...PLUS_MENU_ORDER],
      headingLabels: {},
      showDescriptions: true,
      widthPercent: PLUS_MENU_WIDTH.default,
      resetMenu: () =>
        forcePending("plusMenu", ["pins", "order", "headingLabels", "showDescriptions", "widthPercent"], () =>
          set({
            pins: { ...DEFAULT_PINS },
            order: [...PLUS_MENU_ORDER],
            headingLabels: {},
            showDescriptions: true,
            widthPercent: PLUS_MENU_WIDTH.default,
          }),
        ),
      layout: PLUS_MENU_LAYOUT,
      upgradeSyncedLayout: (remote) => {
        const saved = remote as { layout?: unknown } | null;
        const layout = typeof saved?.layout === "number" ? saved.layout : 0;
        if (layout >= PLUS_MENU_LAYOUT) return;
        const { pins, order } = get();
        const next = migrateV4Order(layout >= 4 ? { pins, order } : migrateLayoutDefaults({ pins, order }));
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
      recentConnectorIds: [],
      usedMcpExamples: [],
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
      version: 5,
      // Saved pins hold every default, so older installs would keep the old layout without this.
      migrate: (persisted, version) => {
        let saved = (persisted ?? {}) as Partial<PlusMenuPrefsState>;
        if (version < 1 && saved.pins) saved = { ...saved, pins: { ...saved.pins, mcp: false } };
        if (version < 4) saved = migrateLayoutDefaults(saved);
        if (version < 5) saved = { ...migrateV4Order(saved), layout: PLUS_MENU_LAYOUT };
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
          headingLabels: normalizeHeadingLabels(saved?.headingLabels),
          showDescriptions: typeof saved?.showDescriptions === "boolean" ? saved.showDescriptions : true,
          widthPercent: clampPlusMenuWidth(saved?.widthPercent),
          layout: typeof saved?.layout === "number" ? saved.layout : current.layout,
          pinnedPromptIds: saved?.pinnedPromptIds ?? [],
          pinnedListIds: saved?.pinnedListIds ?? [],
          recentConnectorIds: Array.isArray(saved?.recentConnectorIds)
            ? saved.recentConnectorIds.filter((id): id is string => typeof id === "string").slice(0, RECENT_CONNECTORS_MAX)
            : [],
          usedMcpExamples: Array.isArray(saved?.usedMcpExamples)
            ? saved.usedMcpExamples.filter((id): id is string => typeof id === "string").slice(0, RECENT_CONNECTORS_MAX)
            : [],
        };
      },
    },
  ),
);

syncAcrossWindows(usePlusMenuPrefsStore);

export function noteConnectorUse(serverId: string): void {
  const recent = usePlusMenuPrefsStore.getState().recentConnectorIds;
  if (recent[0] === serverId) return;
  usePlusMenuPrefsStore.setState({
    recentConnectorIds: [serverId, ...recent.filter((id) => id !== serverId)].slice(0, RECENT_CONNECTORS_MAX),
  });
}

export function mcpToolServerId(toolName: unknown): string | null {
  if (typeof toolName !== "string" || !toolName.startsWith("mcp__")) return null;
  const id = toolName.slice(5).split("__")[0];
  return id || null;
}

export function noteMcpToolUse(toolName: unknown): void {
  const id = mcpToolServerId(toolName);
  if (id) noteConnectorUse(id);
}

/** Connected apps and the skill list render as their own section wherever they sit in the order. */
export const PLUS_MENU_SECTIONS: ReadonlySet<string> = new Set(["connectedApps", "skillList"]);

export function plusRowSegments(rows: readonly string[]): { section: boolean; keys: string[] }[] {
  const segments: { section: boolean; keys: string[] }[] = [];
  for (const key of rows) {
    const section = PLUS_MENU_SECTIONS.has(key);
    const last = segments[segments.length - 1];
    if (!section && last && !last.section) last.keys.push(key);
    else segments.push({ section, keys: [key] });
  }
  return segments;
}

/** The ids now on move to the front, so the ones switched off keep the order they were last on in. */
/** Examples turned on since `before`; with no `before` (first load) only ones never recorded, so a reload reorders nothing. */
export function newlyEnabledExamples(
  before: readonly string[] | null,
  now: readonly string[],
  used: readonly string[],
): string[] {
  return now.filter((id) => !(before ?? used).includes(id));
}

export function noteMcpExamples(ids: readonly string[]): void {
  const used = usePlusMenuPrefsStore.getState().usedMcpExamples;
  const next = [...ids, ...used.filter((id) => !ids.includes(id))].slice(0, RECENT_CONNECTORS_MAX);
  if (next.length === used.length && next.every((id, i) => id === used[i])) return;
  usePlusMenuPrefsStore.setState({ usedMcpExamples: next });
}
