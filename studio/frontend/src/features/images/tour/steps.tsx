// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DIFFUSION_TRAIN_GUIDE_URLS } from "../train/diffusion-train-guides";
import { ReadMore, type TourStep } from "@/features/tour";

const trainStep: TourStep = {
  id: "train",
  target: "images-model",
  title: "Train your own",
  body: (
    <>
      At the bottom of the model picker. It fine-tunes a diffusion LoRA on your
      own pictures, so a model learns your subject or style.
    </>
  ),
};

export function buildImagesTourSteps({
  pageMode,
  trainGuide = "image",
}: {
  pageMode: "create" | "train";
  trainGuide?: keyof typeof DIFFUSION_TRAIN_GUIDE_URLS;
}): TourStep[] {
  if (pageMode === "train") {
    return [
      {
        id: "train-dataset",
        target: "images-train-dataset",
        title: "Your images",
        body: (
          <>
            Drop in a folder, pick a dataset, or start from an example. Captions
            matter here, so fill gaps in the labeling grid before you train.
          </>
        ),
      },
      {
        id: "train-start",
        target: "images-train-start",
        title: "Start training",
        body: (
          <>
            Runs a LoRA on the base model above. Progress and samples appear on
            the right, and finished LoRAs load back into Create.{" "}
            <ReadMore href={DIFFUSION_TRAIN_GUIDE_URLS[trainGuide]} />
          </>
        ),
      },
    ];
  }

  return [
    {
      id: "tools",
      target: "images-tools",
      title: "Pick a tool",
      body: (
        <>
          Create makes new images from words. The rest start from a picture:
          change it, redraw it, paint over a part, extend it, enlarge it or use
          it as a reference.
        </>
      ),
    },
    {
      id: "model",
      target: "images-model",
      title: "Pick a model",
      body: (
        <>
          Image models you have downloaded, plus anything on Hugging Face. The
          model decides which settings appear, such as LoRAs and ControlNet.
        </>
      ),
    },
    {
      id: "settings",
      target: "images-settings",
      title: "Say what to make",
      body: (
        <>
          Type a prompt, add a picture, and pick a size and how many. The
          sliders button at the top right has the rest.
        </>
      ),
    },
    {
      id: "preview",
      target: "images-preview",
      title: "Results",
      body: (
        <>
          Everything you make lands here. Open an image to save it, edit it,
          upscale it, or go back to an earlier version.
        </>
      ),
    },
    trainStep,
  ];
}
