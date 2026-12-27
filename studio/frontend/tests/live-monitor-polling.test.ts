// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

const poller = readSrc("features/monitor/use-live-monitor.ts");

test("open monitors share one loop at the fastest rate asked for", () => {
  assert.match(poller, /Math\.min\(\.\.\.pollers\.values\(\)\)/);
  assert.match(poller, /if \(inFlight \|\| pollers\.size === 0 \|\| document\.hidden\) \{/);
  assert.equal(poller.match(/void poll\(/g)?.length, 1);
});

test("a paused view holds its reading while another monitor keeps polling", () => {
  assert.match(
    readSrc("features/monitor/monitor-page.tsx"),
    /setHeld\(paused \? live : null\);\s*\}\s*return held \?\? live;/,
  );
});
