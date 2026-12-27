// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type DesktopPortStatus,
  parseDesktopPort,
} from "../src/features/settings/api/desktop-port.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const STATUS: DesktopPortStatus = {
  port: 19000,
  envOverride: null,
  restartRequired: true,
};

test("the api calls the desktop commands by name", async () => {
  const calls: unknown[] = [];
  const api = loadWithStubs<
    typeof import("../src/features/settings/api/desktop-port.ts")
  >(new URL("../src/features/settings/api/desktop-port.ts", import.meta.url), {
    "@tauri-apps/api/core": {
      invoke: async (...call: unknown[]) => (calls.push(call), STATUS),
    },
  });
  assert.deepEqual(await api.loadDesktopPort(), STATUS);
  await api.updateDesktopPort(19000);
  await api.updateDesktopPort(null);
  assert.deepEqual(calls, [
    ["get_desktop_port"],
    ["set_desktop_port", { port: 19000 }],
    ["set_desktop_port", { port: null }],
  ]);
});

test("empty is Auto and only whole ports in range parse", () => {
  for (const text of ["", "  "]) assert.equal(parseDesktopPort(text), null);
  for (const [text, port] of [
    ["1024", 1024],
    [" 19000 ", 19000],
    ["65515", 65515],
  ] as const) {
    assert.equal(parseDesktopPort(text), port);
  }
  for (const text of [
    "80",
    "1023",
    "65516",
    "99999",
    "9000.5",
    "-9000",
    "abc",
    "1e4",
  ]) {
    assert.equal(parseDesktopPort(text), undefined, text);
  }
});
