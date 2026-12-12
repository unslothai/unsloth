// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type TurnVerdict = "confirmed" | "unconfirmed";

export interface TurnScores {
  pText: number | null;
  /** The server's end-of-turn verdict; it owns the audio bar. */
  audioFinished: boolean;
}

export function fuseTurn({ pText, audioFinished }: TurnScores, judgeBar: number): TurnVerdict {
  if (!audioFinished) return "unconfirmed";
  // With no judge score, the turn counts as finished.
  return pText === null || pText >= judgeBar ? "confirmed" : "unconfirmed";
}
