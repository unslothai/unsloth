// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { buildImagesTourSteps } from "@/features/images/tour/steps";
import type { TourStep } from "@/features/tour";

const modeStep: TourStep = {
  id: "mode",
  target: "video-mode",
  title: "Train your own",
  body: (
    <>
      Train fine-tunes a diffusion LoRA with the same
      trainer as Images. Finished video LoRAs load here in Video, and image
      LoRAs load in Images.
    </>
  ),
};

export function buildVideoTourSteps({
  pageMode,
  canTrain = true,
}: {
  pageMode: "create" | "train";
  canTrain?: boolean;
}): TourStep[] {
  return pageMode === "train"
    ? [
        modeStep,
        ...buildImagesTourSteps({
          pageMode: "train",
          trainGuide: "video",
        }).filter(
          (step) => step.id !== "mode",
        ),
      ]
    : canTrain
      ? [...createSteps, modeStep]
      : createSteps;
}

const createSteps: TourStep[] = [
  {
    id: "tools",
    target: "video-tools",
    title: "Pick a tool",
    body: (
      <>
        Create makes a clip from words. Animate starts from a picture, Continue
        goes on from the end of a clip, and Restyle redraws one.
      </>
    ),
  },
  {
    id: "model",
    target: "video-model",
    title: "Pick a model",
    body: (
      <>
        Video models run locally, so check the size before you download. What
        the model supports decides which settings appear.
      </>
    ),
  },
  {
    id: "settings",
    target: "video-settings",
    title: "Say what to film",
    body: (
      <>
        Type a prompt, then pick a size and a length. Those two drive memory and
        time most, so start small. The sliders button above your
        videos has the rest.
      </>
    ),
  },
  {
    id: "preview",
    target: "video-preview",
    title: "Results",
    body: (
      <>
        Everything you make lands here. Open a clip to play it, download it, or
        reuse its settings for the next run.
      </>
    ),
  },
];
