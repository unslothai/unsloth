// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Called by tests/studio/playwright_live_pages.py. Reads {name: {source, options}} from stdin and
// prints the pages that the real builder makes of them, with the real libraries.

import path from "node:path";
import { json } from "node:stream/consumers";
import { fileURLToPath } from "node:url";

import { createRuntimeLoader } from "../../src/features/chat/artifacts/react-preview/runtime-loader.ts";
import {
  type BuiltPage,
  type LivePageOptions,
  createPageBuilder,
} from "../../src/features/chat/live/build-page.ts";
import { buildPreviewRuntime } from "../../vite-preview-runtime.ts";

const frontend = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const { files, manifest } = await buildPreviewRuntime(frontend);
const code = new Map(files.map((file) => [file.fileName, file.code]));
const noCompiler = () => Promise.reject(new Error("These pages have no JSX"));
const { livePage } = createPageBuilder({
  runtime: createRuntimeLoader(manifest, async (url) => new TextEncoder().encode(code.get(url))),
  compile: noCompiler,
  compileReact: noCompiler,
});

const pages = (await json(process.stdin)) as Record<string, { source: string; options: LivePageOptions }>;
const built: Record<string, BuiltPage> = {};
for (const [name, { source, options }] of Object.entries(pages)) {
  const page = await livePage({ source, lang: "html", title: name }, options);
  if ("reason" in page) throw new Error(`${name}: ${page.reason}`);
  built[name] = page;
}
process.stdout.write(JSON.stringify(built));
