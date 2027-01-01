// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { AudioSourceSelection } from "../audio-run-request";
import type { EditDelivery, EditMode } from "../edit-adapters";

export const AUDIO_EDIT_STORAGE_KEY = "unsloth_audio_edit_v1";

interface AudioEditState {
  source: AudioSourceSelection | null;
  transcript: string;
  transcriptFor: string | null;
  transcriptTouched: boolean;
  edited: string;
  editedTouched: boolean;
  recipeText: string | null;
  undo: (() => void) | null;
  mode: EditMode;
  delivery: EditDelivery;
  setSource: (source: AudioSourceSelection | null) => void;
  setTranscript: (
    transcript: string,
    transcriptFor?: string | null,
    origin?: "manual" | "automatic",
  ) => void;
  setEdited: (edited: string) => void;
  setMode: (mode: EditMode) => void;
  setDelivery: (delivery: Partial<EditDelivery>) => void;
}

export const useAudioEditStore = create<AudioEditState>()(
  persist(
    (set) => ({
      source: null,
      transcript: "",
      transcriptFor: null,
      transcriptTouched: false,
      edited: "",
      editedTouched: false,
      recipeText: null,
      undo: null,
      mode: "words",
      delivery: { speed: 1, pitchSteps: 0 },
      setSource: (source) => set({ source, undo: null }),
      setTranscript: (transcript, transcriptFor, origin) =>
        set((state) => ({
          transcript,
          transcriptTouched: origin === "manual",
          undo: origin === "automatic" ? state.undo : null,
          ...(transcriptFor !== undefined ? { transcriptFor } : {}),
          ...(state.editedTouched ? {} : { edited: transcript }),
        })),
      setEdited: (edited) => set({ edited, editedTouched: true, undo: null }),
      setMode: (mode) => set({ mode, undo: null }),
      setDelivery: (delivery) =>
        set((state) => ({ delivery: { ...state.delivery, ...delivery }, undo: null })),
    }),
    {
      name: AUDIO_EDIT_STORAGE_KEY,
      version: 1,
      partialize: savedDraft,
    },
  ),
);

function savedDraft(state: AudioEditState) {
  return {
    source: state.source,
    transcript: state.transcript,
    transcriptFor: state.transcriptFor,
    transcriptTouched: state.transcriptTouched,
    edited: state.edited,
    editedTouched: state.editedTouched,
    recipeText: state.recipeText,
    mode: state.mode,
    delivery: state.delivery,
  };
}

function sameDraft(a: ReturnType<typeof savedDraft>, b: ReturnType<typeof savedDraft>) {
  const key = ({ source, ...rest }: typeof a) =>
    JSON.stringify([source?.kind, source?.id, rest]);
  return key(a) === key(b);
}

export function replaceEditDraft(replace: () => void, state = useAudioEditStore.getState()) {
  const before = savedDraft(state);
  replace();
  const after = useAudioEditStore.getState();
  if (sameDraft(before, savedDraft(after))) {
    useAudioEditStore.setState({ undo: state.undo });
    return;
  }
  if (!before.source) return;
  const words = before.edited.trim();
  // Reused recordings also set editedTouched to keep transcription from replacing their words.
  const correction =
    before.editedTouched && words && words !== (before.recipeText ?? before.transcript).trim();
  const original = before.transcriptTouched && before.transcript.trim();
  if (!original && !correction) return;
  if (
    before.source?.id === after.source?.id &&
    before.source?.kind === after.source?.kind &&
    before.transcript === after.transcript &&
    before.edited === after.edited
  ) return;

  const undo = () => {
    if (useAudioEditStore.getState().undo === undo)
      useAudioEditStore.setState({ ...before, undo: null });
  };
  useAudioEditStore.setState({ undo });
}
