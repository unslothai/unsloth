// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { isSubmenuClosing } from "../src/lib/submenu-placement.ts";
import { readSrc } from "./helpers/kit.ts";

test("a portaled submenu keeps its position until both panels are open again", () => {
  let parentState = "open";
  const parent = {
    getAttribute: (name: string) => name === "data-state" ? parentState : null,
  };
  const trigger = {
    closest: (selector: string) => selector === '[role="menu"]' ? parent : null,
  } as unknown as HTMLElement;
  const content = {
    dataset: { state: "open" },
    getAttribute: (name: string) => name === "aria-labelledby" ? "mcp" : null,
    ownerDocument: { getElementById: (id: string) => id === "mcp" ? trigger : null },
  } as unknown as HTMLElement;

  assert.equal(isSubmenuClosing(content), false);
  content.dataset.state = "closed";
  assert.equal(isSubmenuClosing(content), true);
  parentState = "closed";
  // A hover timer can fire after selecting Blender in the closing + menu.
  content.dataset.state = "open";
  assert.equal(isSubmenuClosing(content, trigger), true);
  assert.equal(isSubmenuClosing(content), true);
  parentState = "open";
  assert.equal(isSubmenuClosing(content), false);
  assert.equal(isSubmenuClosing(content, null), false);
});

test("both the + menu offset and the resize observer ignore exit geometry", () => {
  const plus = readSrc("components/assistant-ui/plus-menu-parts.tsx");
  const dropdown = readSrc("components/ui/dropdown-menu.tsx");
  assert.match(plus, /if \(isSubmenuClosing\(element, trigger\)\) return;\s*const chevron/);
  assert.match(dropdown, /const updateContentSize = \(\) => \{\s*if \(isSubmenuClosing\(element\)\) return;/);
});
