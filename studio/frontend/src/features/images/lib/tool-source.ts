// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { WorkflowId } from "../workflows";

export const toolTakesStage = ({
  next,
  open,
  stageId,
  source,
}: {
  next: WorkflowId;
  open: WorkflowId;
  stageId: string | null;
  source: { id: string | null; onStage: boolean; aside: boolean } | null;
}): boolean =>
  next !== "create" &&
  stageId !== null &&
  !(source && (source.onStage || source.aside || next === open || source.id === stageId));

// Reference draws a new image, so picking a picture in the strip only shows it; the reference changes on an explicit use.
// The same with an uploaded picture on any tool: the strip has no tile to get it back from.
export const stripPickShowsOnly = (workflow: WorkflowId, holdsUpload: boolean): boolean =>
  workflow === "reference" || holdsUpload;

// During a run too where the strip only shows pictures: this is how to pick one for the queue.
export const offersStagePicture = ({
  pickShowsOnly,
  hasSource,
  sourceOnStage,
  generating,
}: {
  pickShowsOnly: boolean;
  hasSource: boolean;
  sourceOnStage: boolean;
  generating: boolean;
}): boolean => !sourceOnStage && (pickShowsOnly || (hasSource && !generating));
