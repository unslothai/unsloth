// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ContainmentMode, defineContainmentFlag } from "./containment-flag.ts";

export const SHIP_DEFAULT: ContainmentMode = "contain";

/* Proxy for the Safari 26 find-in-page fix (webkit.org/b/283846). */
export const FIND_IN_PAGE_PROBE = "anchor-name: --unsloth-probe";

/** On documentElement so it is reachable before any thread mounts and flips without a render. */
export const MATH_BLOCK_CONTAINMENT = defineContainmentFlag({
  attribute: "data-math-block-containment",
  global: "__UNSLOTH_MATH_BLOCK_CONTAINMENT__",
  shipDefault: SHIP_DEFAULT,
});

export const MATH_BLOCK_CONTAINMENT_ATTRIBUTE = MATH_BLOCK_CONTAINMENT.attribute;
export const MATH_BLOCK_CONTAINMENT_ON = MATH_BLOCK_CONTAINMENT.on;
export const resolveMathBlockMode = MATH_BLOCK_CONTAINMENT.resolve;
export const installOverrideWatcher = MATH_BLOCK_CONTAINMENT.installWatcher;
