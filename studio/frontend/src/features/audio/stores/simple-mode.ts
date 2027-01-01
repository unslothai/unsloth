// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { SimpleJob, SimpleTool } from "../simple/jobs";
import { audioDraftPersistence } from "./audio-draft-persistence";
import { useAudioMusicStore } from "./audio-music-store";

export interface KeptModel {
  id: string;
  file: string | null;
  loadId?: string | null;
  audioType?: string | null;
  as?: string | null;
}

export interface OpenFailure {
  tool: SimpleTool | null;
  id: string;
  reason: string;
  retry: () => unknown;
  action: { label: string; onClick: () => void } | null;
}

interface SimpleModeState {
  job: SimpleJob | null;
  setJob: (job: SimpleJob | null) => void;
  voice: string;
  setVoice: (voice: string) => void;
  models: Partial<Record<SimpleTool, KeptModel>>;
  setModel: (tool: SimpleTool, model: KeptModel) => void;
  picks: Partial<Record<SimpleTool, KeptModel>>;
  setPick: (tool: SimpleTool, model: KeptModel | null) => void;
  sides: Partial<Record<string, SimpleTool>>;
  failed: OpenFailure | null;
}

export const useSimpleMode = create<SimpleModeState>()(
  persist(
    (set) => ({
      job: null,
      setJob: (job) => {
        const { mode, setMode } = useAudioMusicStore.getState();
        if (job === "sounds") setMode("sfx");
        else if (mode === "sfx") setMode("song");
        set({ job });
      },
      voice: "",
      setVoice: (voice) => set({ voice }),
      models: {},
      setModel: (tool, model) =>
        set(({ models }) => ({ models: { ...models, [tool]: model } })),
      picks: {},
      setPick: (tool, model) =>
        set(({ picks }) => ({
          picks: { ...picks, [tool]: model ?? undefined },
        })),
      sides: {},
      failed: null,
    }),
    audioDraftPersistence(
      "unsloth_audio_simple",
      ({ job, voice, models, sides }: SimpleModeState) => ({
        job,
        voice,
        models,
        sides,
      }),
      ["voice"],
    ),
  ),
);
