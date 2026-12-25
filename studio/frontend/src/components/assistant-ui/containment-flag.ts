// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ContainmentMode = "off" | "contain";

/** An explicit runtime override wins over the probe; a build flag does not. */
export const gateOnEngine = (
  mode: ContainmentMode,
  engineFindsSkippedContent: boolean,
  forcedByRuntime: boolean,
): ContainmentMode =>
  mode !== "contain" || engineFindsSkippedContent || forcedByRuntime ? mode : "off";

export const isRuntimeForced = (runtime: unknown): boolean =>
  runtime === true || runtime === "1" || runtime === "contain";

export type ContainmentFlag = {
  attribute: string;
  on: string;
  global: string;
  shipDefault: ContainmentMode;
  resolve: (runtime: unknown, build: string) => ContainmentMode;
  mode: (
    runtime: unknown,
    build: string,
    engineFindsSkippedContent: boolean,
  ) => ContainmentMode;
  installWatcher: (
    scope: Record<string, unknown>,
    apply: () => ContainmentMode,
  ) => boolean;
};

/**
 * `resolve` takes the runtime global (string, boolean console form or absent) and the build flag
 * (`""` when never set). Unset is the ship default; an unrecognised value deliberately is "off".
 */
export function defineContainmentFlag({
  attribute,
  global,
  shipDefault = "contain",
}: {
  attribute: string;
  global: string;
  shipDefault?: ContainmentMode;
}): ContainmentFlag {
  const resolve = (runtime: unknown, build: string): ContainmentMode => {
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
        ? shipDefault
        : "off";
  };
  return {
    attribute,
    on: "on",
    global,
    shipDefault,
    resolve,
    mode: (runtime, build, engineFindsSkippedContent) =>
      gateOnEngine(
        resolve(runtime, build),
        engineFindsSkippedContent,
        isRuntimeForced(runtime),
      ),
    // Redefines the global as an accessor so assigning it from devtools after load reapplies.
    installWatcher: (scope, apply) => {
      try {
        let held = scope[global];
        Object.defineProperty(scope, global, {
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
        // A hostile global must not fail startup: this runs before the first render.
        return false;
      }
    },
  };
}

/** The document half. `readBuildFlag` must name its VITE_ variable literally: Vite substitutes the text. */
export function bindContainmentFlag(
  flag: ContainmentFlag,
  readBuildFlag: () => string | undefined,
  engineFindsSkippedContent: () => boolean,
) {
  const buildFlag = (): string => {
    try {
      return readBuildFlag() ?? "";
    } catch {
      return "";
    }
  };
  /** Removed rather than set falsy when off, so an unaware install and an off one share the same DOM. */
  const apply = (
    root: Element | null = typeof document === "undefined"
      ? null
      : document.documentElement,
  ): ContainmentMode => {
    const mode = flag.mode(
      (globalThis as Record<string, unknown>)[flag.global],
      buildFlag(),
      engineFindsSkippedContent(),
    );
    if (mode === "contain") root?.setAttribute(flag.attribute, flag.on);
    else root?.removeAttribute(flag.attribute);
    return mode;
  };
  const watch = (
    scope: Record<string, unknown> = globalThis as Record<string, unknown>,
    reapply: () => ContainmentMode = apply,
  ): boolean => flag.installWatcher(scope, reapply);
  return { apply, watch };
}
