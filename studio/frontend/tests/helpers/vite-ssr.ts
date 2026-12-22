// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { fileURLToPath } from "node:url";

import { createServer, type ViteDevServer } from "vite";

import { ICONS, iconsModulePath } from "./icons-module.mjs";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));

/**
 * A Vite server only for `ssrLoadModule`, with vite.config.ts's aliases but none of its plugins.
 * The full config costs each test file several CPU seconds that SSR never uses: Tailwind's ESM
 * loader hook, the CSS plugins, the file watcher and prebundling the whole app for a browser.
 */
export function createSsrServer(): Promise<ViteDevServer> {
  return createServer({
    appType: "custom",
    configFile: false,
    root: ROOT,
    logLevel: "error",
    css: { postcss: { plugins: [] } },
    oxc: { jsx: { runtime: "automatic" } },
    optimizeDeps: { noDiscovery: true, include: [] },
    resolve: {
      alias: [
        { find: "@", replacement: `${ROOT}src` },
        { find: ICONS, replacement: iconsModulePath() },
        {
          find: "@dagrejs/dagre",
          replacement: `${ROOT}node_modules/@dagrejs/dagre/dist/dagre.cjs.js`,
        },
        {
          find: /^react-remove-scroll$/,
          replacement: `${ROOT}src/lib/remove-scroll.tsx`,
        },
      ],
    },
    server: { middlewareMode: true, hmr: false, watch: null, ws: false },
  });
}
