// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** RL metrics keyed as TRL logs them (`rewards/<name>/mean`, `rewards/chosen`), which `objective` runs
 * report. `rl_method` runs use Studio's own names, none of which has a slash. */
export function isRlLogRecord(value: unknown): boolean {
  return (
    typeof value === "object" &&
    value !== null &&
    Object.keys(value).some((key) => key.includes("/"))
  );
}
