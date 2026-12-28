// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const tools = readSrc("features/create/create-tools.tsx");
const layout = readSrc("features/create/create-layout.tsx");
const store = readSrc("features/create/create-store.ts");

test("the side menu can stay expanded or collapsed", () => {
  for (const value of ["hover", "open", "closed"])
    assert.match(layout, new RegExp(`value: "${value}", label:`));
  assert.match(store, /toolMenu: "hover",\s*audioToolMenu: "open",/);
  assert.match(store.slice(store.indexOf("partialize")), /audioToolMenu,[\s\S]*audioToolMenu,/);
});

test("a collapsed side menu never shows a name, but says it", () => {
  const closed = /closed: "([^"]*)"/.exec(tools)?.[1];
  assert.equal(closed, "sr-only");
  assert.match(tools, /menu === "closed"\s*\? \[tool\.label,/);
});

test("an expanded side menu does not cover the page", () => {
  assert.match(tools, /data-tool-menu=\{menu\}/);
  assert.equal(tools.match(/var\(--rail-names,0px\)/g)?.length, 3);
  assert.match(layout, /--tool-strip:max\(calc\([^\]]*var\(--rail-names,0px\)\)/);
});
