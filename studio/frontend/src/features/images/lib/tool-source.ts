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
  source: { id: string | null; onStage: boolean } | null;
}): boolean =>
  next !== "create" &&
  stageId !== null &&
  !(source && (source.onStage || next === open || source.id === stageId));

// Reference draws a new image, so picking a picture in the strip only shows it; the reference changes on an explicit use.
export const stripPickShowsOnly = (workflow: WorkflowId): boolean => workflow === "reference";

// Also during a run in Reference: the strip no longer sets the reference there, so this button is the way to pick one for the queue.
export const offersStagePicture = ({
  workflow,
  hasSource,
  sourceOnStage,
  generating,
}: {
  workflow: WorkflowId;
  hasSource: boolean;
  sourceOnStage: boolean;
  generating: boolean;
}): boolean => !sourceOnStage && (workflow === "reference" || (hasSource && !generating));
