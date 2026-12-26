// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { REASONING_ROW_CONTAINMENT } from "./reasoning-row-containment-mode";
import { bindContainmentFlag } from "./containment-flag";
import { engineFindsSkippedContent } from "./math-block-containment";

export const {
  apply: applyReasoningRowContainment,
  watch: watchReasoningRowContainmentOverride,
} = bindContainmentFlag(
  REASONING_ROW_CONTAINMENT,
  () => import.meta.env.VITE_UNSLOTH_REASONING_ROW_CONTAINMENT,
  engineFindsSkippedContent,
);
