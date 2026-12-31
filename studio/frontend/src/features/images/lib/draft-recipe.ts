// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

interface Drafted {
  width: number;
  height: number;
  steps: number;
  draft?: { width: number; height: number; steps: number } | null;
}

/** "Draft first" shrinks the form again, so it takes the full size and steps. */
export const fullRecipeOf = <T extends Drafted>(image: T): T =>
  image.draft
    ? { ...image, width: image.draft.width, height: image.draft.height, steps: image.draft.steps }
    : image;
