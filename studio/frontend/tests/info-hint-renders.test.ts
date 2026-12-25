// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import React from "react";
import * as jsxRuntime from "react/jsx-runtime";

import { loadWithStubs } from "./helpers/module-stubs.ts";

test("an info hint sits out a render that keeps its text", () => {
  const names = new Proxy({}, { get: (_target, name) => name });
  const { InfoHint } = loadWithStubs<Record<string, { $$typeof: symbol; compare: unknown }>>(
    new URL("../src/components/ui/info-hint.tsx", import.meta.url),
    {
      react: React,
      "react/jsx-runtime": jsxRuntime,
      "@/i18n": names,
      "@/components/ui/tooltip": names,
      "@hugeicons/react": names,
      "@hugeicons/core-free-icons": names,
    },
  );
  assert.equal(InfoHint.$$typeof, Symbol.for("react.memo"));
  // Every prop counts, so one added later cannot be missed.
  assert.equal(InfoHint.compare, null);
});
