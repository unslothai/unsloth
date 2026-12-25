// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** One card of the GPU list, as far as the Images and Video lists judge by it. */
export interface MediaCard {
  index: number;
  memoryGb: number;
  sharedMemory: boolean;
  sharesHostMemory: boolean;
  /** Only where the cards differ in what they run (an old card beside a new one). */
  runs?: {
    denseQuantSupported: boolean;
    denseQuantSchemes: readonly string[];
    slowMediaRows?: Readonly<Record<string, boolean>>;
  };
}

/** The backend's answer: `card` for any model, `cards` for the rows that load elsewhere. */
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

/** Cards of one size that run the same formats give one verdict, so which one a load takes needs no question. */
export function cardsDiffer(cards: readonly MediaCard[] | undefined): boolean {
  return (cards ?? []).some((card) => card.runs || card.memoryGb !== cards?.[0].memoryGb);
}

/** `gpu` as a load on that card sees it. No card, or one this PC does not list: `gpu` itself. */
export function gpuOnCard<
  T extends {
    mediaCards?: readonly MediaCard[];
    loadDeviceMemoryGb: number;
    loadDeviceSharedMemory: boolean;
    loadDeviceSharesHostMemory: boolean;
    denseQuantSupported: boolean;
    denseQuantSchemes: readonly string[];
    slowMediaRows?: Readonly<Record<string, boolean>>;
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
