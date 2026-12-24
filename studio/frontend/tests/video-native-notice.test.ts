// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { videoNavHint } from "../src/config/hardware-verdict.ts";
import { readSrc } from "./helpers/kit.ts";

test("a Mac Chat only install can always open Video, even while the hardware check runs", () => {
  assert.equal(videoNavHint(true, "no_torch"), undefined);
  const sidebar = readSrc("components/app-sidebar.tsx");
  assert.match(sidebar, /!isMacHost,\s*pendingTooltip: t\("shell\.navigation\.videoChecking"\)/);
});
