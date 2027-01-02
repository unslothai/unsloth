// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import React from "react";
import * as jsxRuntime from "react/jsx-runtime";

import { loadWithStubs } from "./helpers/module-stubs.ts";

test("an item of a closed select sits out a render that changes nothing for it", () => {
  const names = new Proxy({}, { get: (_target, name) => name });
  const { SelectItem } = loadWithStubs<Record<string, { $$typeof: symbol; compare: unknown }>>(
    new URL("../src/components/ui/select.tsx", import.meta.url),
    {
      react: React,
      "react/jsx-runtime": jsxRuntime,
      "radix-ui": { Select: names },
      "@/components/ui/dialog": names,
      "@/components/ui/dropdown-glow": names,
      "@/components/ui/select-trigger-class": names,
      "@/lib/tick-icon": names,
      "@/lib/chevron-icons": names,
      "@/lib/snap-padding": names,
      "@/lib/scrollbar-relayout": names,
      "@/lib/window-chrome": names,
      "@/lib/utils": names,
      "@hugeicons/react": names,
    },
  );
  assert.equal(SelectItem.$$typeof, Symbol.for("react.memo"));
  assert.equal(SelectItem.compare, null);
});
