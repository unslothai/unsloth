// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createJSONStorage } from "zustand/middleware";

const version = 1;

function readSaved<Saved>(name: string): Partial<Saved> | undefined {
  try {
    const raw = window.localStorage.getItem(name);
    const saved = raw && JSON.parse(raw);
    return saved?.version === version ? saved.state : undefined;
  } catch {
    // An unreadable record should not block a new edit.
    return undefined;
  }
}

// Zustand persists the whole record even on navigation and transient updates.
// Compare with this tab's last local snapshot, keeping each untouched draft
// from storage. In particular, a clip and its edit ranges travel together.
export function audioDraftPersistence<State, Saved extends object>(
  name: string,
  select: (state: State) => Saved,
  drafts: (keyof Saved)[],
) {
  let previous: Saved | undefined;
  let writing: Saved | undefined;
  return {
    name,
    version,
    storage: createJSONStorage<Saved>(() => {
      const local = window.localStorage;
      return {
        getItem: (key) => local.getItem(key),
        setItem: (key, value) => {
          local.setItem(key, value);
          // A failed save leaves the edit unsaved, so the next one retries it.
          previous = writing;
        },
        removeItem: (key) => local.removeItem(key),
      };
    }),
    onRehydrateStorage: (initial: State) => (loaded?: State) => {
      previous = select(loaded ?? initial);
    },
    partialize: (state: State) => {
      const local = select(state);
      const before = previous;
      writing = local;
      const saved = readSaved<Saved>(name);

      const result = { ...local };
      for (const key of drafts) {
        const value = saved?.[key];
        if (
          local[key] === before?.[key] &&
          value != null &&
          !Array.isArray(value) &&
          typeof value === typeof local[key]
        ) {
          result[key] = value;
        }
      }
      return result;
    },
  };
}
