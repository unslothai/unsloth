// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { permissionOf, permissionSettings } from "../src/features/claw/settings/permission.ts";

test("each permission reads back as itself, and only full access leaves the sandbox", () => {
  for (const permission of ["ask", "auto", "off", "full"] as const) {
    const settings = permissionSettings(permission);
    assert.equal(permissionOf(settings), permission);
    assert.equal(settings.access, permission === "full" ? "full" : "sandbox");
  }
  assert.equal(permissionSettings("full").approvals.mode, "risky");
  assert.equal(permissionOf({ access: "full", approvals: { mode: "never" } }), "full");
});
