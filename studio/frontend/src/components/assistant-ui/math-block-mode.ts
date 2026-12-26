// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type MathBlockMode = "off" | "contain";

export const SHIP_DEFAULT: MathBlockMode = "contain";

/* Proxy for the Safari 26 find-in-page fix (webkit.org/b/283846). */
export const FIND_IN_PAGE_PROBE = "anchor-name: --unsloth-probe";

export const gateOnEngine = (
  mode: MathBlockMode,
  engineFindsSkippedContent: boolean,
  forcedByRuntime: boolean,
): MathBlockMode =>
  mode !== "contain" || engineFindsSkippedContent || forcedByRuntime ? mode : "off";

export const isRuntimeForced = (runtime: unknown): boolean =>
  runtime === true || runtime === "1" || runtime === "contain";

export const resolveMathBlockMode = (
  runtime: unknown,
  build: string,
): MathBlockMode => {
  const raw =
    typeof runtime === "string"
      ? runtime
      : runtime === true
        ? "contain"
        : runtime === false
          ? "off"
          : build;
  return raw === "1" || raw === "contain"
    ? "contain"
    : raw === ""
      ? SHIP_DEFAULT
      : "off";
};

export const MATH_BLOCK_CONTAINMENT_ATTRIBUTE = "data-math-block-containment";
export const MATH_BLOCK_CONTAINMENT_ON = "on";

export const installOverrideWatcher = (
  scope: Record<string, unknown>,
  apply: () => MathBlockMode,
): boolean => {
  try {
    let held = scope.__UNSLOTH_MATH_BLOCK_CONTAINMENT__;
    Object.defineProperty(scope, "__UNSLOTH_MATH_BLOCK_CONTAINMENT__", {
      configurable: true,
      enumerable: true,
      get: () => held,
      set: (next: unknown) => {
        held = next;
        apply();
      },
    });
    return true;
  } catch {
    return false;
  }
};
