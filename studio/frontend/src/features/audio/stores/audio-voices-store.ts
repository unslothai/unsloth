// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import {
  type AudioVoice,
  createVoice,
  deleteVoice,
  listVoices,
  updateVoice,
} from "../api";
import type { AudioVoiceCreateRequest } from "../audio-run-request";

interface AudioVoicesState {
  voices: AudioVoice[];
  loaded: boolean;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  save: (request: AudioVoiceCreateRequest) => Promise<AudioVoice>;
  rename: (
    id: string,
    patch: Pick<AudioVoice, "name" | "transcript" | "language" | "description" | "tags">,
  ) => Promise<void>;
  remove: (id: string) => Promise<void>;
  confirmGone: (id: string) => Promise<boolean>;
}

// A list fetched across a mutation is stale.
let mutations = 0;
let listing: Promise<void> | null = null;

const message = (error: unknown, fallback: string) =>
  error instanceof Error ? error.message : fallback;

/** Not while the list could not be read, or is not there yet. */
export const voiceIsGone = (
  { voices, loaded, error }: Pick<AudioVoicesState, "voices" | "loaded" | "error">,
  id: string | null,
) => loaded && !error && !voices.some((voice) => voice.id === id);

export const useAudioVoicesStore = create<AudioVoicesState>()((set, get) => ({
  voices: [],
  loaded: false,
  loading: false,
  error: null,
  refresh: () =>
    (listing ??= (async () => {
      set({ loading: true });
      try {
        for (;;) {
          const started = mutations;
          const voices = await listVoices();
          if (started === mutations) {
            set({ voices, loaded: true, loading: false, error: null });
            return;
          }
        }
      } catch (error) {
        set({
          loading: false,
          loaded: true,
          error: message(error, "Could not list saved voices."),
        });
      } finally {
        listing = null;
      }
    })()),
  save: async (request) => {
    const voice = await createVoice(request);
    mutations += 1;
    set((state) => ({
      voices: [voice, ...state.voices.filter((item) => item.id !== voice.id)],
    }));
    return voice;
  },
  rename: async (id, patch) => {
    const previous = get().voices.find((voice) => voice.id === id);
    set((state) => ({
      voices: state.voices.map((voice) =>
        voice.id === id ? { ...voice, ...patch } : voice,
      ),
    }));
    try {
      const saved = await updateVoice(id, patch);
      mutations += 1;
      set((state) => ({
        voices: state.voices.map((voice) => (voice.id === id ? saved : voice)),
      }));
    } catch (error) {
      // Restore only this voice: other changes may have finished.
      if (previous) {
        set((state) => ({
          voices: state.voices.map((voice) =>
            voice.id === id ? previous : voice,
          ),
        }));
      }
      throw error;
    }
  },
  remove: async (id) => {
    const before = get().voices;
    const index = before.findIndex((voice) => voice.id === id);
    set({ voices: before.filter((voice) => voice.id !== id) });
    try {
      await deleteVoice(id);
      mutations += 1;
      set((state) => ({
        voices: state.voices.filter((voice) => voice.id !== id),
      }));
    } catch (error) {
      const failed = before[index];
      if (failed) {
        set((state) => {
          if (state.voices.some((voice) => voice.id === id)) return {};
          const voices = [...state.voices];
          voices.splice(Math.min(index, voices.length), 0, failed);
          return { voices };
        });
      }
      throw error;
    }
  },
  // Another window may have saved this voice, so fetch a fresh list.
  confirmGone: async (id) => {
    if (get().loading) await get().refresh();
    await get().refresh();
    const { voices, error } = get();
    return !error && !voices.some((voice) => voice.id === id);
  },
}));
