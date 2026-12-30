// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import { COLOURS, hashOf } from "../records/colours.ts";
import type { StoryCharacter } from "./story-text.ts";

export function castColours(
  cast: readonly StoryCharacter[],
): Map<string, number> {
  const colours = new Map<string, number>();
  const taken = new Set<number>();
  for (const { id, name } of cast) {
    if (colours.has(id)) continue;
    let at = hashOf(name) % COLOURS.length;
    while (taken.has(at)) at = (at + 1) % COLOURS.length;
    colours.set(id, at);
    taken.add(at);
    if (taken.size === COLOURS.length) taken.clear();
  }
  return colours;
}
