// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Names only, as "section.field", or deeper for one color. */
export const UNSENT_PERSONALIZATION_KEY = "unsloth_unsent_personalization";

export function readUnsent(): string[] {
  try {
    const stored: unknown = JSON.parse(
      localStorage.getItem(UNSENT_PERSONALIZATION_KEY) ?? "[]",
    );
    return Array.isArray(stored)
      ? stored.filter((name): name is string => typeof name === "string")
      : [];
  } catch {
    return [];
  }
}

export function addUnsent(names: readonly string[]): void {
  const stored = new Set(readUnsent());
  if (names.every((name) => stored.has(name))) return;
  try {
    localStorage.setItem(
      UNSENT_PERSONALIZATION_KEY,
      JSON.stringify([...stored, ...names.filter((name) => !stored.has(name))]),
    );
  } catch {
    // ignore
  }
}

export function clearUnsent(): void {
  try {
    localStorage.removeItem(UNSENT_PERSONALIZATION_KEY);
  } catch {
    // ignore
  }
}

type Fields = Record<string, unknown>;

function isFields(value: unknown): value is Fields {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

export function changedNames(
  section: string,
  before: object,
  now: object,
): string[] {
  return Object.entries(now).flatMap(([key, value]) => {
    const name = `${section}.${key}`;
    const old = (before as Fields)[key];
    if (Object.is(old, value)) return [];
    if (isFields(old) && isFields(value)) return changedNames(name, old, value);
    return JSON.stringify(old) === JSON.stringify(value) ? [] : [name];
  });
}

export function keepUnsent<T extends object>(
  section: string,
  remote: T,
  local: T,
  unsent: ReadonlySet<string>,
): T {
  const kept = { ...remote } as Fields;
  for (const [key, value] of Object.entries(local)) {
    const name = `${section}.${key}`;
    const theirs = kept[key];
    if (unsent.has(name)) kept[key] = value;
    else if (isFields(theirs) && isFields(value)) {
      kept[key] = keepUnsent(name, theirs, value, unsent);
    }
  }
  return kept as T;
}

const RETRY_FIRST_MS = 2_000;
const RETRY_MAX_MS = 60_000;

export function retryDelay(failures: number): number {
  return Math.min(RETRY_FIRST_MS * 2 ** Math.min(failures, 10), RETRY_MAX_MS);
}
