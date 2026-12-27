// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** From the server: what the first paid picture of a reply asks. */
export type PaidPicture = { model: string; provider: string; limit: number };

export function paidPictureFrom(raw: unknown): PaidPicture | undefined {
  const card = raw as Partial<PaidPicture> | null | undefined;
  return typeof card?.model === "string" && typeof card.provider === "string"
    ? { model: card.model, provider: card.provider, limit: Number(card.limit) || 1 }
    : undefined;
}
