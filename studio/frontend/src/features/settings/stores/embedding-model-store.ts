// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import {
  type EmbeddingModelSettings,
  loadEmbeddingModelSettings,
} from "../api/embedding-model";

interface EmbeddingModelState {
  settings: EmbeddingModelSettings | null;
  loadError: string | null;
  revision: number;
  applySettings: (settings: EmbeddingModelSettings) => void;
  beginSave: () => number;
  isSaveCurrent: (reservation: number) => boolean;
  save: (
    request: () => Promise<EmbeddingModelSettings>,
    reservation?: number,
  ) => Promise<boolean>;
  /** Takes no save-order slot, so it cannot retire an in-flight selection. */
  applyResidency: (
    request: () => Promise<EmbeddingModelSettings>,
  ) => Promise<void>;
  load: () => Promise<void>;
}

let latestLoad = 0;

let latestSave = 0;
let savesInFlight = 0;
let saveWasSuperseded = false;

export const useEmbeddingModelStore = create<EmbeddingModelState>(
  (set, get) => ({
    settings: null,
    loadError: null,
    revision: 0,
    applySettings: (settings) =>
      set((state) => ({
        settings,
        loadError: null,
        revision: state.revision + 1,
      })),
    beginSave: () => ++latestSave,
    isSaveCurrent: (reservation) => reservation === latestSave,
    save: async (request, reservation) => {
      const save = reservation ?? ++latestSave;
      // After a slow preflight, an older selection must not be written last.
      if (save !== latestSave) return false;
      savesInFlight += 1;
      try {
        const settings = await request();
        if (save !== latestSave) {
          saveWasSuperseded = true;
          return false;
        }
        get().applySettings(settings);
        return true;
      } catch (error) {
        if (save !== latestSave) {
          saveWasSuperseded = true;
          return false;
        }
        if (savesInFlight > 1) saveWasSuperseded = true;
        throw error;
      } finally {
        savesInFlight -= 1;
        if (savesInFlight === 0 && saveWasSuperseded) {
          saveWasSuperseded = false;
          void get().load();
        }
      }
    },
    applyResidency: async (request) => {
      savesInFlight += 1;
      try {
        const settings = await request();
        if (savesInFlight > 1) {
          saveWasSuperseded = true;
          return;
        }
        get().applySettings(settings);
      } finally {
        savesInFlight -= 1;
        if (savesInFlight === 0 && saveWasSuperseded) {
          saveWasSuperseded = false;
          void get().load();
        }
      }
    },
    load: async () => {
      const revision = get().revision;
      const load = ++latestLoad;
      const stale = () => get().revision !== revision || load !== latestLoad;
      try {
        const settings = await loadEmbeddingModelSettings();
        if (stale()) return;
        set({ settings, loadError: null });
      } catch (error) {
        if (stale()) return;
        set({
          loadError: error instanceof Error ? error.message : "",
        });
      }
    },
  }),
);
