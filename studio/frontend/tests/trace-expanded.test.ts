// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

import { TraceExpandedContext, useTraceVisibility } from "../src/components/assistant-ui/trace-expanded.ts";

test("the agent's setting opens everything, and Chat keeps its own", () => {
  const Shown = () => useTraceVisibility("collapsed");
  const inside = (value: boolean) =>
    renderToStaticMarkup(createElement(TraceExpandedContext.Provider, { value }, createElement(Shown)));
  assert.equal(renderToStaticMarkup(createElement(Shown)), "collapsed");
  assert.equal(inside(false), "collapsed");
  assert.equal(inside(true), "expanded");
});
