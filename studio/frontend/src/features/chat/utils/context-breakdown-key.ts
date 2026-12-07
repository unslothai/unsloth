// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A cached /context split may only be shown for the chat, model and settings that produced it.
export function contextBreakdownScope(state: {
  params: { checkpoint?: string | null };
  activeThreadId?: string | null;
  queuedSettingsEpoch: number;
}): string {
  return JSON.stringify([state.params.checkpoint ?? null, state.activeThreadId ?? null, state.queuedSettingsEpoch]);
}

export function contextBreakdownKey(scope: string, branchSignature: string): string {
  return `${scope}\n${branchSignature}`;
}

export function breakdownInScope(key: string | null, scope: string): boolean {
  return key !== null && key.startsWith(`${scope}\n`);
}
