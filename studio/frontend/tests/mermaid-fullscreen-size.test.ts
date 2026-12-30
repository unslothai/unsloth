// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrcAsync } from "./helpers/kit.ts";

test("the fullscreen diagram keeps a width in WebKit, and fixed widths stay", async () => {
  const css = await readSrcAsync("index.css");
  assert.match(
    css,
    /\[data-streamdown="mermaid"\] \[role="img"\] > svg\[width="100%"\] \{\s*width: 100%;/,
  );
});

test("the fullscreen diagram starts below the desktop title bar", async () => {
  const css = await readSrcAsync("index.css");
  assert.match(
    css,
    /body > \[role="button"\]:has\(> \[role="presentation"\]\) \{\s*top: var\(--studio-window-chrome-top, 0px\);/,
  );
});
