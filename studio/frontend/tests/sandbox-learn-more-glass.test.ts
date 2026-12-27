// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("the sandbox picker's Learn more link opts out of the glass menu-item highlight rim", () => {
  const select = readSrc("features/chat/permission-mode-select.tsx");
  const start = select.indexOf(
    "<DropdownMenuPrimitive.Item",
    select.indexOf("levelPickerTitle"),
  );
  const item = select.slice(start, select.indexOf(">", start));
  assert.match(item, /shadow-none!/);
});
