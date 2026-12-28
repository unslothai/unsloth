// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext, useContext } from "react";
import { create } from "zustand";

import type { AudioGalleryClip } from "../api";
import type { AudioSourceSelection } from "../audio-run-request";

const Clips = createContext<readonly AudioGalleryClip[]>([]);
export const AudioClipsProvider = Clips.Provider;
export const useAudioClips = () => useContext(Clips);

// False while the persistently mounted Audio page is hidden, so nothing keeps the mic.
const Shown = createContext(true);
export const AudioPageShownProvider = Shown.Provider;
export const useAudioPageShown = () => useContext(Shown);

const EXTENSIONS = "wav mp3 flac ogg oga opus m4a aac webm mp4".split(" ");
export const AUDIO_ACCEPT = `audio/*,${EXTENSIONS.map((ext) => `.${ext}`).join(",")}`;

export interface AudioSourceInputHandle {
  focus: () => void;
  browse: () => void;
  pick: (source: AudioSourceSelection) => void;
  markExpired: () => void;
  record: () => void;
  stop: () => void;
}

export const useSourceRecording = create<{ on: boolean }>(() => ({ on: false }));
