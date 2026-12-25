// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type TileFonts = Pick<FontFaceSet, "status" | "load">;
export type TileText = { font: string; letter: string };

/**
 * Repaints once the fonts of tiles drawn too early have loaded. Each font is waited for once and never
 * through `fonts.ready`: WebKitGTK leaves that resolved while a later font loads, so a repaint that
 * waited on it again ran forever and froze the page (#24580).
 */
export function createFontRepaint(
  repaint: () => void,
): (fonts: TileFonts | undefined, drawn: readonly TileText[]) => void {
  const waited = new Set<string>();
  return (fonts, drawn) => {
    if (!fonts || fonts.status === "loaded") {
      return;
    }
    const loads: Promise<unknown>[] = [];
    for (const { font, letter } of drawn) {
      const key = `${letter}|${font}`;
      if (waited.has(key)) {
        continue;
      }
      waited.add(key);
      loads.push(fonts.load(font, letter));
    }
    if (loads.length > 0) {
      void Promise.allSettled(loads).then(repaint);
    }
  };
}
