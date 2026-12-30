// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const SHOWN = 3;

export const firstFew = (parts: readonly string[], separator = ", ") =>
  parts.slice(0, SHOWN).join(separator) +
  (parts.length > SHOWN ? `${separator}+${parts.length - SHOWN}` : "");

/** Which of many failed, and why: "a.png, b.png, c.png, +4: The file is in use." */
export function nameFailures(
  failures: readonly { name: string; reason: unknown }[],
): string {
  const byReason = new Map<string, string[]>();
  for (const { name, reason } of failures) {
    const why = reason instanceof Error ? reason.message : String(reason);
    byReason.set(why, [...(byReason.get(why) ?? []), name]);
  }
  return firstFew(
    [...byReason].map(([why, names]) => `${firstFew(names)}: ${why}`),
    "\n",
  );
}
