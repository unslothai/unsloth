// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Plugin } from "vite";

const RADIX_SELECT = /[\\/]node_modules[\\/]@radix-ui[\\/]react-select[\\/]dist[\\/]index\.m?js(?:$|\?)/;
const VIEWPORT_STYLE =
  /jsx\(\s*"style",\s*\{\s*dangerouslySetInnerHTML:\s*\{\s*__html:\s*`(\[data-radix-select-viewport\][^`$]*)`\s*\},\s*nonce\s*\}\s*\)/g;

/** The library's code without the viewport's <style>, and the CSS that it held. */
export function dropViewportStyle(code: string): { code: string; css: string[] } {
  const css: string[] = [];
  const out = code.replace(VIEWPORT_STYLE, (_match, text: string) => {
    css.push(text);
    return "null";
  });
  return { code: out, css };
}

/** Radix Select mounts a <style> per open menu, and WebKit rebuilds the page's styles when it goes; index.css has the rules. */
export function selectViewportStyle(): Plugin {
  return {
    name: "select-viewport-style",
    enforce: "pre",
    transform: {
      filter: { id: RADIX_SELECT, code: "data-radix-select-viewport" },
      handler(code) {
        const { code: out, css } = dropViewportStyle(code);
        return css.length === 1 ? { code: out, map: null } : null;
      },
    },
  };
}
