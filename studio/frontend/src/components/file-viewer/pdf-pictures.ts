// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** WebKitGTK before 2.54 empties a picture that a worker transfers, so there PDF.js sends its pixels instead. */
export function pdfPictureOptions(
  classes: Pick<DOMTokenList, "contains"> = document.documentElement.classList,
): { isOffscreenCanvasSupported?: false } {
  return classes.contains("webkit-legacy-compositor") ? { isOffscreenCanvasSupported: false } : {};
}
