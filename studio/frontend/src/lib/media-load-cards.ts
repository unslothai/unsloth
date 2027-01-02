// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { MediaOffers } from "./media-offers.ts";

export interface MediaCard {
  index: number;
  memoryGb: number;
  sharedMemory: boolean;
  sharesHostMemory: boolean;
  runs?: {
    denseQuantSupported: boolean;
    denseQuantSchemes: readonly string[];
    slowMediaRows?: Readonly<Record<string, boolean>>;
    mediaOffers?: MediaOffers | null;
  };
}

export interface MediaLoadCards {
  card: number | null;
  cards: Readonly<Record<string, number>>;
}

export function normalizeMediaLoadCards(raw: unknown): MediaLoadCards | null {
  const answer = raw as { card?: unknown; cards?: unknown } | null | undefined;
  if (typeof answer?.card !== "number") return null;
  const cards = answer.cards && typeof answer.cards === "object" ? Object.entries(answer.cards) : [];
  return {
    card: answer.card,
    cards: Object.fromEntries(
      cards
        .filter((entry): entry is [string, number] => typeof entry[1] === "number")
        .map(([id, card]) => [id.toLowerCase(), card]),
    ),
  };
}

export function cardForRow(answer: MediaLoadCards | null | undefined, id?: string): number | null {
  if (!answer) return null;
  return (id === undefined ? undefined : answer.cards[id.trim().toLowerCase()]) ?? answer.card;
}

export function cardsDiffer(cards: readonly MediaCard[] | undefined): boolean {
  return (cards ?? []).some((card) => card.runs || card.memoryGb !== cards?.[0].memoryGb);
}

export function gpuOnCard<
  T extends {
    mediaCards?: readonly MediaCard[];
    loadDeviceMemoryGb: number;
    loadDeviceSharedMemory: boolean;
    loadDeviceSharesHostMemory: boolean;
    denseQuantSupported: boolean;
    denseQuantSchemes: readonly string[];
    slowMediaRows?: Readonly<Record<string, boolean>>;
    mediaOffers?: MediaOffers | null;
  },
>(gpu: T, index: number | null | undefined): T {
  const card = gpu.mediaCards?.find((c) => c.index === index);
  if (!card) return gpu;
  return {
    ...gpu,
    ...card.runs,
    loadDeviceMemoryGb: card.memoryGb,
    loadDeviceSharedMemory: card.sharedMemory,
    loadDeviceSharesHostMemory: card.sharesHostMemory,
  };
}
