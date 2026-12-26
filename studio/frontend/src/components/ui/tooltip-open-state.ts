// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function resolveTooltipOpen(state: {
  blocked: boolean;
  controlledOpen?: boolean;
  dismissedUntilOwnerResets: boolean;
  hoverOpen: boolean;
  clickOpen: boolean;
}): boolean {
  if (state.blocked) return false;
  if (state.controlledOpen !== undefined) {
    return state.controlledOpen && !state.dismissedUntilOwnerResets;
  }
  return state.hoverOpen || state.clickOpen;
}
