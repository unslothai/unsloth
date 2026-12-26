// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type FenceMode = "off" | "defer" | "tokenize" | "window";

// "window" can stall Chrome scrolls.
export const SHIP_DEFAULT: FenceMode = "defer";

export const resolveFenceMode = (
  runtime: unknown,
  build: string,
): FenceMode => {
  const raw =
    typeof runtime === "string"
      ? runtime
      : runtime === true
        ? "defer"
        : runtime === false
          ? "off"
          : build;
  return raw === "1" || raw === "defer"
    ? "defer"
    : raw === "tokenize"
      ? "tokenize"
      : raw === "window"
        ? "window"
        : raw === ""
          ? SHIP_DEFAULT
          : "off";
};
