// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isWebKitGTK } from "@/components/ui/theme-view-transition";
import { bindContainmentFlag } from "./containment-flag";
import { engineFindsSkippedContent } from "./math-block-containment";
import { MESSAGE_ROW_CONTAINMENT } from "./message-row-containment-mode";

const webKitGTK = (): boolean =>
  typeof navigator !== "undefined"
  && isWebKitGTK(navigator.platform, navigator.userAgent);

/** Rows mounted while off are not observed, so a runtime switch on applies to threads opened after it. */
export const {
  apply: applyMessageRowContainment,
  watch: watchMessageRowContainmentOverride,
} = bindContainmentFlag(
  MESSAGE_ROW_CONTAINMENT,
  () => import.meta.env.VITE_UNSLOTH_MESSAGE_ROW_CONTAINMENT,
  () => engineFindsSkippedContent() && !webKitGTK(),
);
