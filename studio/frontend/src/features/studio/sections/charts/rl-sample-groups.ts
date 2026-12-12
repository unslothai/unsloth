// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const KEEP_GROUPS = 12;

export function newestSeq(groups: readonly { seq: number }[], floor = 0): number {
  return groups.reduce((max, g) => Math.max(max, g.seq), floor);
}

// The newest groups, plus the one being browsed even when it is older than those: a trim must
// never move the card to another sample while the user reads it. Seqs already seen are dropped,
// so a late or overlapping poll can neither duplicate a group nor bring an old one back.
export function keepNewest<T extends { seq: number }>(
  prev: T[],
  fresh: T[],
  selectedSeq: number | null = null,
): T[] {
  let newest = newestSeq(prev);
  const unseen = fresh.filter((g) => {
    if (g.seq <= newest) return false;
    newest = g.seq;
    return true;
  });
  const all = [...prev, ...unseen];
  const kept = all.slice(-KEEP_GROUPS);
  if (selectedSeq === null || kept.some((g) => g.seq === selectedSeq)) {
    return kept;
  }
  const selected = all.find((g) => g.seq === selectedSeq);
  return selected ? [selected, ...kept] : kept;
}

// The selection is a group's seq, not its position. null follows the newest group; a selection
// that is gone (a new run) falls to the oldest kept.
export function shownIndex(
  groups: readonly { seq: number }[],
  selectedSeq: number | null,
): number {
  if (selectedSeq === null) {
    return groups.length - 1;
  }
  return Math.max(
    0,
    groups.findIndex((g) => g.seq === selectedSeq),
  );
}

export interface SamplesView<T> {
  groups: T[];
  selectedSeq: number | null;
  loaded: boolean;
  error: string | null;
}

export type SamplesAction<T> =
  | { type: "newRun" }
  | { type: "polled"; fresh: T[] }
  | { type: "failed"; error: string }
  | { type: "select"; seq: number | null };

export function emptySamples<T>(): SamplesView<T> {
  return { groups: [], selectedSeq: null, loaded: false, error: null };
}

// Only a new run clears the card; a run ending keeps what was being read.
export function samplesReducer<T extends { seq: number }>(
  view: SamplesView<T>,
  action: SamplesAction<T>,
): SamplesView<T> {
  switch (action.type) {
    case "newRun":
      return emptySamples();
    case "polled":
      return {
        ...view,
        groups: keepNewest(view.groups, action.fresh, view.selectedSeq),
        loaded: true,
        error: null,
      };
    case "failed":
      return { ...view, loaded: true, error: action.error };
    case "select":
      return { ...view, selectedSeq: action.seq };
  }
}

// A tick that finds the last request still out is skipped rather than stacked behind it.
export function oneAtATime(run: () => Promise<void>): () => Promise<void> {
  let inFlight = false;
  return async () => {
    if (inFlight) return;
    inFlight = true;
    try {
      await run();
    } finally {
      inFlight = false;
    }
  };
}
