// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* Split from math-block-mode.ts: this touches import.meta.env and document, which tests cannot run. */

import { bindContainmentFlag } from "./containment-flag";
import { FIND_IN_PAGE_PROBE, MATH_BLOCK_CONTAINMENT } from "./math-block-mode";

/** Answered by proxy (see FIND_IN_PAGE_PROBE); without CSS.supports the answer is no. */
export const engineFindsSkippedContent = (): boolean => {
  try {
    return typeof CSS !== "undefined" && typeof CSS.supports === "function"
      ? CSS.supports(FIND_IN_PAGE_PROBE)
      : false;
  } catch {
    return false;
  }
};

export const {
  apply: applyMathBlockContainment,
  watch: watchMathBlockContainmentOverride,
} = bindContainmentFlag(
  MATH_BLOCK_CONTAINMENT,
  () => import.meta.env.VITE_UNSLOTH_MATH_BLOCK_CONTAINMENT,
  engineFindsSkippedContent,
);
