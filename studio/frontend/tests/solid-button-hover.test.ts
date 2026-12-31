// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

const src = fileURLToPath(new URL("../src/", import.meta.url));

// A label in the page colour is unreadable once the hover colour of another variant is under it.
test("a Button with a light label on a solid fill keeps its fill while hovered", () => {
  let seen = 0;
  const lost: string[] = [];
  for (const file of readdirSync(src, { recursive: true, encoding: "utf8" })) {
    if (!file.endsWith(".tsx")) continue;
    const text = readFileSync(src + file, "utf8");
    for (const [, props] of text.matchAll(/<Button\s((?:[^>]|=>)*?)(?<!=)>/g)) {
      seen += 1;
      if (!/["\s]bg-(action|foreground|primary)["\s]/.test(props)) continue;
      if (!/["\s]text-(background|primary-foreground)["\s]/.test(props)) continue;
      if (!/hover:bg-/.test(props) && !/variant="(dark|primary)"/.test(props)) lost.push(file);
    }
  }
  assert.ok(seen > 0, "the search finds the buttons");
  assert.deepEqual(lost, []);
});
