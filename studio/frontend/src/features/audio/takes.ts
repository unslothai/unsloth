// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

import { newMusicGroupId } from "./music/music-policy";

export const useSpeechTakes = create<{
  two: boolean;
  set: (two: boolean) => void;
}>()(
  persist((set) => ({ two: false, set: (two) => set({ two }) }), {
    name: "unsloth_audio_two_takes",
    version: 1,
  }),
);

export interface TakeFields {
  take?: number;
  group_id?: string;
}

/** A fixed seed would make both takes the same recording. */
export function seedForTake<T>(
  options: Record<string, T>,
  index: number,
): Record<string, T | number> {
  const { seed } = options;
  return index > 0 && typeof seed === "number" && seed >= 0
    ? { ...options, seed: seed + index }
    : options;
}

export async function eachTake(
  make: (take: TakeFields, index: number, last: boolean) => Promise<void>,
  signal: AbortSignal,
  two = useSpeechTakes.getState().two,
): Promise<void> {
  if (!two) return make({}, 0, true);
  const group_id = newMusicGroupId();
  await make({ take: 1, group_id }, 0, false);
  try {
    await make({ take: 2, group_id }, 1, true);
  } catch (error) {
    if (signal.aborted) return;
    throw new Error(
      `The first take is saved. The second one failed: ${error instanceof Error ? error.message : "unknown error"}`,
    );
  }
}
