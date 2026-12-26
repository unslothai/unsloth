// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { WorkflowId } from "../workflows";

/** Whether opening a tool starts it on the gallery picture behind the stage. Never over an upload that is on it, or by pressing the open tool again. */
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
