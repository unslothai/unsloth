// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "../../lib/api-base.ts";
import { isWebKitGTK } from "../ui/theme-view-transition.ts";

export const GRID_COLLAPSE_REASONING_ENABLED = true;

// Only engines where a page that loops forever can't lock the reader out of Studio.
export const LIVE_PAGES_ENABLED =
  typeof navigator !== "undefined" &&
  (/Chrom(e|ium)\//.test(navigator.userAgent) || (isTauri && isWebKitGTK(navigator.platform, navigator.userAgent)));
