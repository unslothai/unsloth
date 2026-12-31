// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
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
    /body > \[role="button"\]:has\(> \[role="presentation"\]\) \{\s*border-top: var\(--studio-window-chrome-top, 0px\) solid transparent;/,
  );
});

test("Streamdown's viewer still has the markup the selectors rely on", () => {
  const dist = new URL("../node_modules/streamdown/dist/", import.meta.url);
  const source = readdirSync(dist)
    .filter((name) => name.endsWith(".js"))
    .map((name) => readFileSync(new URL(name, dist), "utf8"))
    .join("\n");
  const viewer = source.split("createPortal(").find((part) => part.includes("fullscreen:true"));
  assert.match(
    viewer ?? "",
    /^jsxs\("div",\{[^[]*role:"button",tabIndex:0,children:\[jsx\("button",\{className:\w+\("[^"]*"\),onClick:\w+,title:\w+\.exitFullscreen,[^{]*\{size:20\}\)\}\),jsx\("div",\{className:\w+\("[^"]*"\),onClick:[^{}]*,onKeyDown:(\w+)=>\1\.stopPropagation\(\),role:"presentation",.{1,200}fullscreen:true.{1,40}document\.body\)/s,
  );
  assert.match(source, /"data-streamdown":"mermaid",.{1,400}role:"img"/s);
});
