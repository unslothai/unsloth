// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const DEFAULT_KEEP_RUNNING_WHEN_TAB_CLOSED = true;

export function tabCloseRunFields(keepRunningWhenTabClosed: boolean): {
  stopWhenUnattended?: true;
} {
  return keepRunningWhenTabClosed ? {} : { stopWhenUnattended: true };
}
