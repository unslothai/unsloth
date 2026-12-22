// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Relative with .ts: the node tests import this file and cannot resolve @/.
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../lib/sync-across-windows.ts";
import {
  type MenuPrefs,
  PLUS_MENU_WIDTH,
  type PlusMenuHeadingId,
  type PlusMenuItemId,
  clampPlusMenuWidth,
  isPlusMenuHeading,
  knownMenuEntries,
  menuPrefsActions,
  normalizeHeadingLabels,
  slotMissingItems,
} from "../chat/stores/plus-menu-prefs-store.ts";
import { forcePending } from "../settings/lib/client-prefs-pending.ts";

export type AgentMenuItemId =
  | Extract<
      PlusMenuItemId,
      | "addFiles"
      | "library"
      | "webSearch"
      | "chatWithFiles"
      | "skills"
      | "browserUse"
      | "mcp"
      | "createImage"
      | "deepResearch"
    >
  | "scheduleJob"
  | "commands";
type Entry = AgentMenuItemId | PlusMenuHeadingId;

export const AGENT_MENU_ORDER: Entry[] = [
  "heading:add",
  "addFiles",
  "library",
  "heading:tools",
  "webSearch",
  "chatWithFiles",
  "skills",
  "browserUse",
  "mcp",
  "createImage",
  "deepResearch",
  "scheduleJob",
  "commands",
];

const DEFAULT_PINS = Object.fromEntries(
  AGENT_MENU_ORDER.filter((entry) => !isPlusMenuHeading(entry)).map((id) => [id, true]),
) as Record<AgentMenuItemId, boolean>;

export function normalizeAgentMenuOrder(saved: unknown): Entry[] {
  if (!Array.isArray(saved)) return [...AGENT_MENU_ORDER];
  return slotMissingItems(knownMenuEntries(saved, AGENT_MENU_ORDER), AGENT_MENU_ORDER);
}

const defaults = () => ({
  pins: { ...DEFAULT_PINS },
  order: [...AGENT_MENU_ORDER],
  headingLabels: {} as Record<string, string>,
  showDescriptions: true,
  widthPercent: PLUS_MENU_WIDTH.default as number,
});

export interface AgentMenuPrefsState extends MenuPrefs<AgentMenuItemId> {
  resetMenu: () => void;
}

export function agentMenuAtDefaults(state: AgentMenuPrefsState): boolean {
  const base = defaults();
  return (Object.keys(base) as (keyof typeof base)[]).every(
    (key) => JSON.stringify(state[key]) === JSON.stringify(base[key]),
  );
}

export const useAgentMenuPrefsStore = create<AgentMenuPrefsState>()(
  persist(
    (set) => ({
      ...defaults(),
      ...menuPrefsActions<AgentMenuItemId>(set, normalizeAgentMenuOrder),
      resetMenu: () => forcePending("agentMenu", Object.keys(defaults()), () => set(defaults())),
    }),
    {
      name: "unsloth_agent_menu",
      merge: (persisted, current) => {
        const saved = persisted as Partial<AgentMenuPrefsState> | undefined;
        const pins = Object.keys(DEFAULT_PINS).map((id) => [id, saved?.pins?.[id as AgentMenuItemId] !== false]);
        return {
          ...current,
          pins: Object.fromEntries(pins),
          order: normalizeAgentMenuOrder(saved?.order),
          headingLabels: normalizeHeadingLabels(saved?.headingLabels),
          showDescriptions: saved?.showDescriptions !== false,
          widthPercent: clampPlusMenuWidth(saved?.widthPercent),
        };
      },
    },
  ),
);

syncAcrossWindows(useAgentMenuPrefsStore);
