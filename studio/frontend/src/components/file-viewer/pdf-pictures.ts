// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** WebKitGTK before 2.54 empties worker-transferred pictures, so PDF.js sends pixels there. */
export function sendsPixels(classes: Pick<DOMTokenList, "contains"> = document.documentElement.classList): boolean {
  return classes.contains("webkit-legacy-compositor");
}
