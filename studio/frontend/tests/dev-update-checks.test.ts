// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Dev servers must not run desktop/runtime update checks.

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

test("automatic update checks are off in dev", () => {
  const hook = readSrc("hooks/use-web-update-check.ts");
  assert.match(hook, /enabled = !import\.meta\.env\.DEV/);
  const provider = readSrc("app/provider.tsx");
  assert.match(provider, /const AUTO_UPDATE_CHECKS_ALLOWED = !import\.meta\.env\.DEV/);
  assert.equal(
    (provider.match(/enabled=\{AUTO_UPDATE_CHECKS_ALLOWED/g) ?? []).length,
    3,
  );
});
