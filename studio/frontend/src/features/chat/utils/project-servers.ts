// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** null means every server that is on, including ones turned on later. */
export function withProjectServer(
  chosen: readonly string[] | null,
  on: readonly string[],
  id: string,
  use: boolean,
): string[] | null {
  const current = chosen ?? on;
  const next = use ? [...current.filter((other) => other !== id), id] : current.filter((other) => other !== id);
  return on.every((server) => next.includes(server)) ? null : next;
}
