// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import {
  createJSONStorage,
  persist,
  type StateStorage,
} from "zustand/middleware";
import type { SkillRecord } from "../api/skills-api";

export type ThreadSkillsHandler = {
  setOn: (on: boolean | null) => boolean;
  /** True while a saved chat owns the switch, so installation-wide edits must not touch it. */
  savedChatOwnsSwitch?: () => boolean;
  onGlobalChange?: (on: boolean | null) => void;
  setSkillEnabled: (
    name: string,
    enabled: boolean,
  ) => Promise<SkillRecord | null>;
  setAllSkillsEnabled: (
    enabled: boolean | null,
  ) => Promise<readonly SkillRecord[] | null>;
  onBaseSkillsUpdated?: (skills: readonly SkillRecord[]) => void;
};

export type SkillsCatalogBridge = {
  getBaseSkills: () => readonly SkillRecord[];
  isInitialized: () => boolean;
  setThreadSkillOverrides: (overrides: Record<string, boolean> | null) => void;
  listSkills: (force?: boolean) => Promise<readonly SkillRecord[]>;
  invalidateContextUsage: () => void;
};

let threadSkillsHandler: ThreadSkillsHandler | null = null;
let skillsCatalogBridge: SkillsCatalogBridge | null = null;

export function registerThreadSkillsHandler(
  handler: ThreadSkillsHandler | null,
): () => void {
  threadSkillsHandler = handler;
  return () => {
    if (threadSkillsHandler === handler) {
      threadSkillsHandler = null;
    }
  };
}

export function getThreadSkillsHandler(): ThreadSkillsHandler | null {
  return threadSkillsHandler;
}

export function registerSkillsCatalogBridge(
  bridge: SkillsCatalogBridge | null,
): () => void {
  skillsCatalogBridge = bridge;
  return () => {
    if (skillsCatalogBridge === bridge) {
      skillsCatalogBridge = null;
    }
  };
}

export function getSkillsCatalogBridge(): SkillsCatalogBridge | null {
  return skillsCatalogBridge;
}

// Skills switch: off hides the pill and skill tools; unset follows whether a skill is ticked.
interface SkillsSwitchState {
  on: boolean | null;
  globalOn: boolean | null;
  setOn: (on: boolean | null) => void;
  syncLiveOn: (on: boolean | null) => void;
}

let suppressPersistWrite = false;

const guardedStorage: StateStorage = {
  getItem: (name) =>
    typeof localStorage === "undefined" ? null : localStorage.getItem(name),
  setItem: (name, value) => {
    if (suppressPersistWrite || typeof localStorage === "undefined") return;
    localStorage.setItem(name, value);
  },
  removeItem: (name) => {
    if (suppressPersistWrite || typeof localStorage === "undefined") return;
    localStorage.removeItem(name);
  },
};

export const useSkillsSwitchStore = create<SkillsSwitchState>()(
  persist(
    (set, get) => ({
      on: null,
      globalOn: null,
      setOn: (on) => {
        if (threadSkillsHandler?.setOn(on)) return;
        set({ on, globalOn: on });
        threadSkillsHandler?.onGlobalChange?.(on);
      },
      syncLiveOn: (on) => {
        if (get().on === on) return;
        suppressPersistWrite = true;
        try {
          set({ on });
        } finally {
          suppressPersistWrite = false;
        }
      },
    }),
    {
      name: "unsloth_chat_skills_on",
      storage: createJSONStorage(() => guardedStorage),
      partialize: (state) => ({ on: state.globalOn }),
      merge: (persistedState, currentState) => {
        const savedOn =
          (persistedState as { on?: boolean | null } | undefined)?.on ?? null;
        return {
          ...currentState,
          on: savedOn,
          globalOn: savedOn,
        };
      },
    },
  ),
);

export function getGlobalSkillsOn(): boolean | null {
  return useSkillsSwitchStore.getState().globalOn;
}

export function skillsSwitchedOn(
  on: boolean | null,
  enabledCount: number,
): boolean {
  return on ?? enabledCount > 0;
}
