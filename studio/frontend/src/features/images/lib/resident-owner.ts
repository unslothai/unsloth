// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DiffusionStatus } from "../api";

export const HELD_BY_OTHER_ACCOUNT_NOTICE =
  "Another account has an image model loaded. Select and load a model to generate with your own.";

/** Another account's model (yours: false) reads as idle, since generating or ejecting against it fails. */
export function ownDiffusionStatus(status: DiffusionStatus): DiffusionStatus {
  return status.yours === false ? { ...status, loaded: false } : status;
}

export function heldByOtherAccount(status: DiffusionStatus | null): boolean {
  return status?.yours === false;
}
