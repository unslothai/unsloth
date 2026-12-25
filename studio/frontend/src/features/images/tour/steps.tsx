// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DIFFUSION_TRAIN_GUIDE_URLS } from "../train/diffusion-train-guides";
import { ReadMore, type TourStep } from "@/features/tour";

const modeStep: TourStep = {
  id: "mode",
  target: "images-mode",
  title: "Train your own",
  body: (
    <>
      Train fine-tunes a diffusion LoRA on your own pictures. Everything else
      happens in Create.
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
      modeStep,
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
          sliders button opens every other setting, on Basic, Advanced or All.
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
    modeStep,
  ];
}
