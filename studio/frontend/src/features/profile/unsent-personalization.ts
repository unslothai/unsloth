// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Names only, as "section.field": the values are already in each setting's own store. */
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
    // The edit is still sent this session.
  }
}

export function clearUnsent(): void {
  try {
    localStorage.removeItem(UNSENT_PERSONALIZATION_KEY);
  } catch {
    // ignore
  }
}

function same(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  return (
    typeof a === "object" &&
    typeof b === "object" &&
    JSON.stringify(a) === JSON.stringify(b)
  );
}

export function changedNames<T extends object>(
  section: string,
  before: T,
  now: T,
): string[] {
  return (Object.keys(now) as (keyof T & string)[])
    .filter((key) => !same(before[key], now[key]))
    .map((key) => `${section}.${key}`);
}

export function keepUnsent<T extends object>(
  section: string,
  remote: T,
  local: T,
  unsent: ReadonlySet<string>,
): T {
  const kept = Object.entries(local).filter(([key]) =>
    unsent.has(`${section}.${key}`),
  );
  return { ...remote, ...Object.fromEntries(kept) };
}

const RETRY_FIRST_MS = 2_000;
const RETRY_MAX_MS = 60_000;

export function retryDelay(failures: number): number {
  return Math.min(RETRY_FIRST_MS * 2 ** Math.min(failures, 10), RETRY_MAX_MS);
}
