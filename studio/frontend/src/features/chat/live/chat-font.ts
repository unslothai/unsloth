// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import inter from "@fontsource-variable/inter/files/inter-latin-wght-normal.woff2?url";
import { UI_FONT_SIZE_RANGE, useAppearanceCustomStore } from "../../settings/stores/appearance-custom-store";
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

export const chatFontNow = (): PageFont | null => latest;

export async function chatFont(): Promise<PageFont> {
  const chat = document.querySelector(".aui-thread-root") ?? document.body;
  const family = getComputedStyle(chat).fontFamily;
  const size = useAppearanceCustomStore.getState().customization.uiFontSize ?? UI_FONT_SIZE_RANGE.default;
  if (!/^["']?Inter Variable/.test(family)) {
    if (latest?.family !== family || latest.size !== size) latest = { family, face: "", size };
    return latest;
  }
  face ??= loadInter();
  try {
    const file = await face;
    if (latest?.family !== family || latest.face !== file || latest.size !== size) latest = { family, face: file, size };
    return latest;
  } catch {
    face = null;
    return { family, face: "", size };
  }
}
