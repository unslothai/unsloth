// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import captain from "./captain.mp3";
import clock from "./clock.mp3";
import dragon from "./dragon.mp3";
import kettleOther from "./kettle-other.mp3";
import kettleNoisy from "./kettle-noisy.mp3";
import kettle from "./kettle.mp3";
import rain from "./rain.mp3";
import bass from "./song-bass.mp3";
import drums from "./song-drums.mp3";
import other from "./song-other.mp3";
import vocals from "./song-vocals.mp3";
import thursday from "./thursday.mp3";
import tuesday from "./tuesday.mp3";
import waves from "./waves.mp3";

export interface SoundExample {
  id: string;
  title: string;
  text: string;
  src: string;
  palette: number;
}

export const SPEECH_EXAMPLES: readonly SoundExample[] = [
  {
    id: "kettle",
    title: "A warm welcome",
    text: "The kettle's on, the door's open, and there's a chair with your name on it.",
    src: kettle,
    palette: 6,
  },
  {
    id: "captain",
    title: "From the flight deck",
    text: "Good evening from the flight deck. It's a clear night, and if you look to your left, you'll see the whole coast lit up.",
    src: captain,
    palette: 0,
  },
  {
    id: "dragon",
    title: "Once upon a time",
    text: "Once upon a time, a very small dragon was afraid of the dark.",
    src: dragon,
    palette: 5,
  },
];

export const EDIT_EXAMPLE = {
  before: { text: "The launch moves to Tuesday.", src: tuesday },
  after: { text: "The launch moves to Thursday.", src: thursday },
} as const;

export const SOUND_EXAMPLES: readonly SoundExample[] = [
  {
    id: "rain",
    title: "Rain on a window",
    text: "Steady rain on a window at night, close and calm",
    src: rain,
    palette: 3,
  },
  {
    id: "waves",
    title: "Waves on a beach",
    text: "Slow waves breaking on a sandy beach, wide and distant",
    src: waves,
    palette: 9,
  },
  {
    id: "clock",
    title: "A clock in the hall",
    text: "An old clock ticking in a quiet hall, with a little echo",
    src: clock,
    palette: 7,
  },
];

export const CLEAN_EXAMPLE = { before: kettleNoisy, after: kettle } as const;

export const VOICE_EXAMPLE = { before: kettle, after: kettleOther } as const;

export const SONG_PARTS = [
  { id: "vocals", src: vocals },
  { id: "drums", src: drums },
  { id: "bass", src: bass },
  { id: "other", src: other },
] as const;
