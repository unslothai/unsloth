// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const MAX_UPSCALE_SIDE = 2048;
const MULTIPLE = 16;

/** Both engines stop at 2048 a side, round to 16 and refuse a result no larger than the source (null). */
export function upscaledSize(
  { width, height }: { width: number; height: number },
  factor: number,
): { width: number; height: number } | null {
  const longest = Math.max(width, height);
  const by = Math.min(factor, MAX_UPSCALE_SIDE / longest);
  const side = (length: number) =>
    Math.max(MULTIPLE, Math.round((length * by) / MULTIPLE) * MULTIPLE);
  const size = { width: side(width), height: side(height) };
  return Math.max(size.width, size.height) > longest ? size : null;
}
