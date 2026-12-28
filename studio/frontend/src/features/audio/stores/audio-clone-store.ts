// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readLastPrompt, saveLastPrompt } from "@/lib/last-prompt";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import {
  type AudioSourceSelection,
  REFERENCE_MAX_SECONDS,
} from "../audio-run-request";

const AUDIO_CLONE_STORAGE_KEY = "unsloth_audio_clone_v1";

// Clone sends only the first 30 s of the reference.
export function referenceTranscript(next: AudioSourceSelection | null): string {
  if (!next || (next.durationS ?? 0) > REFERENCE_MAX_SECONDS) return "";
  return next.transcript || "";
}

interface AudioCloneState {
  reference: AudioSourceSelection | null;
  referenceText: string;
  text: string;
  language: string;
  toolValues: Record<string, unknown>;
  setReference: (reference: AudioSourceSelection | null) => void;
  adoptReference: (next: AudioSourceSelection | null) => void;
  setReferenceText: (referenceText: string) => void;
  applyTranscript: (source: AudioSourceSelection, text: string) => void;
  setText: (text: string) => void;
  setLanguage: (language: string) => void;
  setToolValue: (key: string, value: unknown) => void;
}

const MAX_TOOL_VALUES = 200;

export const withoutCopiedVoices = (values: Record<string, unknown>) =>
  Object.fromEntries(
    Object.entries(values).filter(
      ([key, value]) =>
        !(
          key.endsWith(":speak-voice") &&
          (value as { source?: unknown } | null)?.source === "saved"
        ),
    ),
  );

/** The text of the page for copied voices, which is gone, goes to Create unless something is written there. */
const withoutOldPage = (stored: unknown): Partial<AudioCloneState> => {
  const kept = (stored ?? {}) as Partial<AudioCloneState>;
  if (!kept.text?.trim() || readLastPrompt("audio").trim()) return kept;
  saveLastPrompt("audio", kept.text);
  return { ...kept, text: "" };
};

export const useAudioCloneStore = create<AudioCloneState>()(
  persist(
    (set) => ({
      reference: null,
      referenceText: "",
      text: "",
      language: "",
      toolValues: {},
      setReference: (reference) => set({ reference }),
      // What one recording says is not what the next one says, also when it was typed.
      adoptReference: (next) =>
        set((state) => ({
          reference: next,
          referenceText:
            next && next.id === state.reference?.id
              ? state.referenceText
              : referenceTranscript(next),
          language: (!state.language && next?.language) || state.language,
        })),
      setReferenceText: (referenceText) => set({ referenceText }),
      applyTranscript: (source, text) =>
        set((state) =>
          state.reference?.kind === source.kind &&
          state.reference.id === source.id
            ? {
                reference: { ...state.reference, transcript: text },
                referenceText: text,
              }
            : {},
        ),
      setText: (text) => set({ text }),
      setLanguage: (language) => set({ language }),
      setToolValue: (key, value) =>
        set((state) => {
          const entries = Object.entries(state.toolValues).filter(
            ([existing]) => existing !== key,
          );
          const kept =
            entries.length >= MAX_TOOL_VALUES
              ? entries.slice(entries.length - MAX_TOOL_VALUES + 1)
              : entries;
          return { toolValues: { ...Object.fromEntries(kept), [key]: value } };
        }),
    }),
    {
      name: AUDIO_CLONE_STORAGE_KEY,
      version: 2,
      migrate: withoutOldPage,
      partialize: (state) => ({
        reference: state.reference,
        referenceText: state.referenceText,
        text: state.text,
        language: state.language,
        toolValues: state.toolValues,
      }),
      merge: (stored, state) => {
        const kept = (stored ?? {}) as Partial<AudioCloneState>;
        return {
          ...state,
          ...kept,
          toolValues: withoutCopiedVoices(kept.toolValues ?? {}),
        };
      },
    },
  ),
);
