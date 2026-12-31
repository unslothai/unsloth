// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  DEFAULT_PERMISSIONS,
  DEFAULT_RULE,
  localSiteRule,
  siteAlwaysAllowed,
} from "../src/features/browser/agent/permissions.ts";

test("Always allow on a private site saves a rule for that host alone and leaves actions asking", () => {
  const saved = localSiteRule("http://192.168.1.20:8123/lovelace", DEFAULT_PERMISSIONS);
  assert.deepEqual(saved, { site: "192.168.1.20", rule: { ...DEFAULT_RULE, browsing: "allow", hostOnly: true } });
  const permissions = { ...DEFAULT_PERMISSIONS, sites: { [saved!.site]: saved!.rule } };
  assert.equal(siteAlwaysAllowed("https://192.168.1.20/", permissions), true);
  assert.equal(siteAlwaysAllowed("http://192.168.1.21/", permissions), false);
  assert.equal(localSiteRule("http://homeassistant:8123/", DEFAULT_PERMISSIONS), null);
  assert.equal(localSiteRule("http://[fd00::20]/", DEFAULT_PERMISSIONS), null);
});
