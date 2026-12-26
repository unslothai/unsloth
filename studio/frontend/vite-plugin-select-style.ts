// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Plugin } from "vite";

const RADIX_SELECT = /[\\/]node_modules[\\/]@radix-ui[\\/]react-select[\\/]dist[\\/]index\.mjs(?:$|\?)/;
const VIEWPORT_STYLE = /jsx\(\s*"style",\s*\{\s*dangerouslySetInnerHTML:\s*\{\s*__html:\s*`([^`]*)`\s*\},\s*nonce\s*\}\s*\)/g;
/** index.css holds the same rules. */
export const VIEWPORT_CSS =
  "[data-radix-select-viewport]{scrollbar-width:none;-ms-overflow-style:none;-webkit-overflow-scrolling:touch;}[data-radix-select-viewport]::-webkit-scrollbar{display:none}";

/** The library's code without the viewport's <style>; null when the library no longer has exactly that tag. */
export function dropViewportStyle(code: string): string | null {
  const [style, ...others] = code.matchAll(VIEWPORT_STYLE);
  if (!style || others.length > 0 || style[1] !== VIEWPORT_CSS) return null;
  return code.replace(style[0], "null");
}

/** Radix Select mounts a <style> per open menu, and WebKit rebuilds the page's styles when it goes. */
export function selectViewportStyle(): Plugin {
  return {
    name: "select-viewport-style",
    enforce: "pre",
    transform: {
      filter: { id: RADIX_SELECT },
      handler(code) {
        const out = dropViewportStyle(code);
        return out === null ? null : { code: out, map: null };
      },
    },
  };
}
