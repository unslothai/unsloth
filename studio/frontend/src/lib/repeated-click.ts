// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** For lists that delete without asking: the row below moves up, so a double click's second half would delete it too. */
export function onceOnDoubleClick(
  action: () => void,
): (event?: { detail: number }) => void {
  return (event) => {
    if (!event || event.detail <= 1) action();
  };
}
