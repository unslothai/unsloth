// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const DEFAULT_PRESET_NAME = "Default";

export function configKey(value: unknown): string {
  return JSON.stringify(value ?? null);
}

export function getBuiltinVariantName(usedNames: Set<string>): string {
  let suffix = 1;
  let candidate = `${DEFAULT_PRESET_NAME} ${suffix}`;
  while (usedNames.has(candidate)) {
    suffix += 1;
    candidate = `${DEFAULT_PRESET_NAME} ${suffix}`;
  }
  return candidate;
}

export function closestResolutionIndex(
  presets: [number, number][],
  targetWidth: number,
  targetHeight: number,
): number {
  if (presets.length === 0) {
    return 0;
  }
  const targetAspect = targetWidth / targetHeight;
  const targetArea = targetWidth * targetHeight;
  let bestIndex = 0;
  let bestScore = Number.POSITIVE_INFINITY;
  presets.forEach(([width, height], index) => {
    const aspectDistance = Math.abs(Math.log(width / height / targetAspect));
    const areaDistance = Math.abs(Math.log((width * height) / targetArea));
    const score = aspectDistance * 4 + areaDistance;
    if (score < bestScore) {
      bestScore = score;
      bestIndex = index;
    }
  });
  return bestIndex;
}

export function closestDurationIndex(
  durations: Array<{ seconds: number }>,
  targetSeconds: number,
): number {
  if (durations.length === 0) {
    return 0;
  }
  let bestIndex = 0;
  let bestDistance = Number.POSITIVE_INFINITY;
  durations.forEach(({ seconds }, index) => {
    const distance = Math.abs(seconds - targetSeconds);
    if (distance < bestDistance) {
      bestDistance = distance;
      bestIndex = index;
    }
  });
  return bestIndex;
}

/** A page nobody touched stores its own empty values: those must not outrank the model loaded by the next visit. */
export function storedByUntouchedPage<Params extends object>(
  stored: { activePreset: string; currentParams: Params },
  empty: Params,
): boolean {
  return (
    stored.activePreset === DEFAULT_PRESET_NAME &&
    (Object.keys(empty) as Array<keyof Params>).every(
      (key) => (stored.currentParams[key] ?? null) === (empty[key] ?? null),
    )
  );
}

/** Stored recipes block only initial seeding. */
export function shouldApplyModelDefaults(
  alreadySeeded: boolean,
  storedRecipe: boolean,
  supersededByUser = false,
): boolean {
  return !supersededByUser && (alreadySeeded || !storedRecipe);
}

export function reloadedValue<Value>(current: Value, formerDefault: Value, nextDefault: Value): Value {
  return current === formerDefault ? nextDefault : current;
}

/** Without restore, a Default-only store is a fresh page. */
export function hydratedParams<Params>(
  currentParams: Params,
  active: { name: string; params: Params },
  restoreWorkingParams: boolean,
): Params | null {
  if (restoreWorkingParams) {
    return currentParams;
  }
  return active.name === DEFAULT_PRESET_NAME ? null : active.params;
}

/** Sends a recipe only when it differs from the last one stored by this page: an untouched window that closes must not undo what another window stored since. */
export async function storeChangedRecipe(
  stored: { current: string | null },
  recipe: object,
  send: () => Promise<{ saved: boolean } | void>,
): Promise<void> {
  const key = configKey(recipe);
  if (stored.current === key) return;
  // An answer that got lost may still have been stored.
  stored.current = null;
  if ((await send())?.saved) stored.current = key;
}
