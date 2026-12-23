// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { blobToDataUrl } from "../../../lib/image-fit.ts";

const FONT_FACE_PATTERN = /@font-face\{[^}]*\}/g;

/** KaTeX's stylesheet with the fonts `body` uses embedded and the others left out. */
export async function formulaCss(body: string): Promise<string> {
  const { default: css } = await import("katex/dist/katex.min.css?inline");
  return embedFormulaFonts(css, body, fontDataUrl);
}

async function fontDataUrl(url: string): Promise<string> {
  // Vite inlines the smallest fonts, and the page's CSP refuses fetch() on data: URLs.
  if (url.startsWith("data:")) return url;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url}`);
  return blobToDataUrl(await response.blob());
}

export async function embedFormulaFonts(
  css: string,
  body: string,
  load: (url: string) => Promise<string>,
): Promise<string> {
  const classes = new Set(
    [...body.matchAll(/ class="([^"]*)"/g)].flatMap(([, names]) => names.split(/\s+/)),
  );
  const used = [...css.replace(FONT_FACE_PATTERN, "").matchAll(/([^{}]+)\{([^{}]*)\}/g)]
    .filter(([, selectors]) =>
      selectors
        .split(",")
        .some((one) => (one.match(/\.[\w-]+/g) ?? []).every((name) => classes.has(name.slice(1)))),
    )
    .map(([, , style]) => style);
  const parts = await Promise.all(
    css.split(/(@font-face\{[^}]*\})/).map(async (part) => {
      const family = /^@font-face.*?(KaTeX_\w+)/.exec(part)?.[1];
      const url = /url\(["']?([^"')]+)["']?\)/.exec(part)?.[1];
      if (!family || !url) return part;
      const needed = [family, "font-style:italic", "font-weight:700"].every(
        (trait) =>
          !part.includes(trait) ||
          used.some(
            (style) =>
              style.includes(trait) && (!style.includes("KaTeX_") || style.includes(family)),
          ),
      );
      return needed ? part.replace(url, await load(url)) : "";
    }),
  );
  return parts.join("");
}
