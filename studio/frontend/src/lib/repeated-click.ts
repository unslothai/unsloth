// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function onceOnDoubleClick(
  action: () => void,
): (event?: { detail: number }) => void {
  return (event) => {
    if (!event || event.detail <= 1) action();
  };
}
