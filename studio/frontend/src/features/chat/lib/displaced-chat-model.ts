// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type DisplacedChatModel = { checkpoint: string; variant: string | null };

// Set while a character's load has evicted the chat's model.
let displaced: DisplacedChatModel | null = null;

export function markChatModelDisplaced(model: DisplacedChatModel): void {
  displaced = model;
}

export function displacedChatModel(): DisplacedChatModel | null {
  return displaced;
}

export function clearChatModelDisplaced(model?: DisplacedChatModel): void {
  if (!model || displaced === model) displaced = null;
}

export function isDisplacedChatSelection(checkpoint: string, variant: string | null | undefined): boolean {
  return displaced !== null && displaced.checkpoint === checkpoint && displaced.variant === (variant ?? null);
}
