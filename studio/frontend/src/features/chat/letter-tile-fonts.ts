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
  await fonts.ready;
}

/** Repaints after late fonts load, waiting once per font: awaiting fonts.ready each time froze WebKitGTK (#24580). */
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
