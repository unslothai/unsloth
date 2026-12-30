// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// authFetch caches the URL, so sync waits for the Desktop port.

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const read = (path: string) => readFile(new URL(path, import.meta.url), "utf8");

test("the startup pin and override sync waits for the Desktop shell", async () => {
  const root = await read("../src/app/routes/__root.tsx");
  const start = root.indexOf("void backfillModelOverrides();");
  assert.ok(start > 0, "root no longer starts the override backfill");
  const effectStart = root.lastIndexOf("useEffect(() => {", start);
  const effect = root.slice(effectStart, root.indexOf("]);", start) + 3);
  assert.match(effect, /return startPinsSync\(\);/);
  assert.match(effect, /if \(isAuthFlowRoute \|\| !desktopShellReady\) \{\s*return;\s*\}/);
  assert.match(effect, /\}, \[isAuthFlowRoute, desktopShellReady\]\);$/);
  assert.ok(root.indexOf("const desktopShellReady = useDesktopShellReady();") < effectStart);

  assert.match(await read("../src/app/desktop-shell-ready.ts"), /const shellReady = createFlag\(!isTauri\);/);
  const provider = await read("../src/app/provider.tsx");
  assert.match(provider, /const canMountApp = status === "running" && desktopAuthReady;/);
  assert.match(provider, /setDesktopShellReady\(canMountApp && appShellReady\);/);
});
