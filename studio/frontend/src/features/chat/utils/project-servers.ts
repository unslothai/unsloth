// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function withProjectServer(
  chosen: readonly string[] | null,
  on: readonly string[],
  id: string,
  use: boolean,
): string[] {
  const current = chosen ?? on;
  const rest = current.filter((other) => other !== id);
  return use ? [...rest, id] : rest;
}
