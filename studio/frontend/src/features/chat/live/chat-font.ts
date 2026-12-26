// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The chat's typeface for drawings and pages in replies. They can't load anything from Studio, so Inter
// goes along inside them. Others are the system's own.

import inter from "@fontsource-variable/inter/files/inter-latin-wght-normal.woff2?url";
import type { PageFont } from "./build-page";

let face: Promise<string> | null = null;
let latest: PageFont | null = null;

async function loadInter(): Promise<string> {
  const response = await fetch(inter);
  if (!response.ok) throw new Error(`font: ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const text = Array.from(bytes, (byte) => String.fromCharCode(byte)).join("");
  return (
    '@font-face{font-family:"Inter Variable";font-weight:100 900;' +
    `src:url(data:font/woff2;base64,${btoa(text)}) format("woff2")}`
  );
}

/** The answer of the last `chatFont()`, for a first picture that can't wait. */
export const chatFontNow = (): PageFont | null => latest;

export async function chatFont(): Promise<PageFont> {
  const chat = document.querySelector(".aui-thread-root") ?? document.body;
  const family = getComputedStyle(chat).fontFamily;
  if (!/^["']?Inter Variable/.test(family)) {
    if (latest?.family !== family) latest = { family, face: "" };
    return latest;
  }
  face ??= loadInter();
  try {
    const file = await face;
    // The same object, so nothing is drawn again for it.
    if (latest?.family !== family || latest.face !== file) latest = { family, face: file };
    return latest;
  } catch {
    // The next page tries again. This one has the font after it in the list.
    face = null;
    return { family, face: "" };
  }
}
