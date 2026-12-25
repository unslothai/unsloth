// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type TileFonts = Pick<FontFaceSet, "status" | "load" | "ready">;
export type TileText = { family: string; letter: string };

async function settled(fonts: TileFonts, { family, letter }: TileText) {
  try {
    await fonts.load(`600 16px ${family}`, letter);
  } catch {
    // Missing in this web view, or the font failed.
  }
  // Imported fonts reach the page a moment later: the repaint picks them up too.
  await fonts.ready;
}

/**
 * Repaints once the fonts of tiles drawn too early have loaded. Each is waited for once, at any size:
 * WebKitGTK can leave `fonts.ready` resolved while a font loads, so waiting on it at every repaint
 * never ended and froze the page (#24580).
 */
export function createFontRepaint(
  repaint: () => void,
): (fonts: TileFonts | undefined, drawn: readonly TileText[]) => void {
  const waited = new Set<string>();
  return (fonts, drawn) => {
    if (!fonts || fonts.status === "loaded") {
      return;
    }
    const loads: Promise<void>[] = [];
    for (const text of drawn) {
      const key = `${text.letter}|${text.family}`;
      if (!waited.has(key)) {
        waited.add(key);
        loads.push(settled(fonts, text));
      }
    }
    if (loads.length > 0) {
      void Promise.all(loads).then(repaint);
    }
  };
}
