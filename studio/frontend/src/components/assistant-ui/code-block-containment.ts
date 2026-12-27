// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { CODE_BLOCK_CONTAINMENT } from "./code-block-containment-mode";
import { bindContainmentFlag } from "./containment-flag";
import { engineFindsSkippedContent } from "./math-block-containment";

export const {
  apply: applyCodeBlockContainment,
  watch: watchCodeBlockContainmentOverride,
} = bindContainmentFlag(
  CODE_BLOCK_CONTAINMENT,
  () => import.meta.env.VITE_UNSLOTH_CODE_BLOCK_CONTAINMENT,
  engineFindsSkippedContent,
);
