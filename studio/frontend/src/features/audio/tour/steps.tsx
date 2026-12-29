// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TourStep } from "@/features/tour";

const outputStep: TourStep = {
  id: "output",
  target: "audio-output",
  title: "Output",
  body: (
    <>
      What you make lands here and plays. Press one to open it, with its
      words and what you can do next.
    </>
  ),
};

const STEPS: TourStep[] = [
  {
    id: "mode",
    target: "audio-mode",
    title: "Pick a tool",
    body: (
      <>
        Make speech, voices, music and sounds. Or start from a recording:
        change the voice or the words, clean it up, split a song, or turn
        talking into text.
      </>
    ),
  },
  {
    id: "box",
    target: "audio-settings",
    title: "Say what you want",
    body: <>Fill this in and press the arrow. That is all there is.</>,
  },
  {
    id: "model",
    target: "audio-model",
    title: "Choose the model",
    body: (
      <>
        Everything runs on this computer. Each tool lists only the models that
        can do it, and remembers the one you used last.
      </>
    ),
  },
  outputStep,
];

export const buildAudioTourSteps = (transcribing: boolean): TourStep[] =>
  transcribing ? STEPS.filter((step) => step !== outputStep) : STEPS;
