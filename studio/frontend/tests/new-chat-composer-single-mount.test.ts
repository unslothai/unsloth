// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrcAsync } from "./helpers/kit.ts";

// thread.isEmpty is false while a thread loads, so a dock gated on `!thread.isEmpty` mounted a
// composer at the bottom of a new chat and unmounted it ~100-200ms later for the welcome screen's.
// A menu opened on the first composer closed with it (the WebKit permission-pill flake in CI).
test("a loading new chat does not mount the docked composer ahead of the welcome one", async () => {
  const thread = await readSrcAsync("components/assistant-ui/thread.tsx");

  const dock = thread.indexOf("<ThreadComposerDock");
  assert.notEqual(dock, -1);
  const gate = thread.slice(thread.lastIndexOf("<AuiIf", dock), dock);
  assert.match(gate, /!thread\.isEmpty && !thread\.isLoading/);
  assert.doesNotMatch(gate, /\|\|\s*!thread\.isEmpty\s*\|\|/);

  const welcome = thread.indexOf("<ThreadWelcome");
  assert.notEqual(welcome, -1);
  const welcomeGate = thread.slice(thread.lastIndexOf("<AuiIf", welcome), welcome);
  assert.match(welcomeGate, /thread\.isEmpty && !thread\.isLoading/);
});
