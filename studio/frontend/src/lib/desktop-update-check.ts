// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

let check: (() => void) | null = null;

export function setDesktopUpdateCheck(next: () => void): () => void {
  check = next;
  return () => {
    if (check === next) check = null;
  };
}

export function checkForDesktopUpdate(): void {
  check?.();
}
