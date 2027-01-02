// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { turnRequiresLegacyStream } from "../src/features/chat/api/durable-gate.ts";
import { normalizePlusMenuOrder } from "../src/features/chat/stores/plus-menu-prefs-store.ts";
import {
  COMPUTER_USE_TOOL,
  alwaysAllowableApp,
  computerCallFullySaid,
  computerCallWhy,
  computerUseAsk,
  describeComputerCall,
  plainComputerResult,
} from "../src/features/computer-use/summary.ts";

const describe = (args: unknown) => describeComputerCall(JSON.stringify(args));

test("a computer call reads as steps, in the order they run", () => {
  const chain = [
    { action: "type", text: "hello world", submit: true },
    { action: "key", keys: "cmd+s" },
    { action: "open_app", name: "Safari" },
  ];
  assert.deepEqual(
    describeComputerCall(`{"action": "click", "x": 512.4, "y": 300, "then": ${JSON.stringify(chain)}}`),
    ['Click at (512, 300)', 'Type "hello world" and press Enter', "Press cmd+s", "Open Safari"],
  );
});

test("typed text is shown in full, since the user approves it", () => {
  const long = "x".repeat(300);
  assert.equal(describe({ action: "type", text: long })[0], `Type "${long}"`);
});

test("other dialects still read as steps", () => {
  assert.deepEqual(describe({ action: "left_click", coordinate: [10, 20] }), ["Click at (10, 20)"]);
  assert.deepEqual(describe({ actions: [{ type: "keypress", keys: ["CTRL", "L"] }] }), ["Press CTRL+L"]);
  assert.deepEqual(describe({ action: "drag", x: 1, y: 2, to_x: 30, to_y: 40 }), ["Drag from (1, 2) to (30, 40)"]);
  assert.deepEqual(describe({ action: "scroll", direction: "up" }), ["Scroll up"]);
  assert.deepEqual(describe({ action: "fly" }), ["Do: fly"]);
});

test("the model's note on a call is one short line, and never a step", () => {
  const args = { action: "click", x: 1, y: 2, why: "  Open the\n Downloads folder " };
  assert.equal(computerCallWhy(JSON.stringify(args)), "Open the Downloads folder");
  assert.deepEqual(describe(args), ["Click at (1, 2)"]);
  assert.equal(computerCallWhy(JSON.stringify({ action: "click", why: "y".repeat(200) })).length, 80);
  assert.equal(computerCallWhy(JSON.stringify({ action: "click", why: 7 })), "");
  assert.equal(computerCallWhy('{"action": "cli'), "");
});

test("a call the steps do not fully say is shown as sent too", () => {
  const said = (args: unknown) => computerCallFullySaid(JSON.stringify(args));
  assert.equal(said({ action: "click", x: 1, y: 2, why: "Open", then: [{ action: "type", text: "hi", submit: true }] }), true);
  assert.equal(said({ actions: [{ type: "keypress", keys: ["CTRL", "L"] }] }), true);
  assert.equal(said({ action: "type", content: "send this text", press_enter: true }), false);
  assert.equal(said({ action: "click", x: 1, y: 2, button: "right" }), false);
  assert.equal(said({ action: "key", keys: "tab", repeat: 9 }), false);
  assert.equal(said({ action: "input_text", text: "x" }), false);
  assert.equal(said({ action: "click", x: 1, y: 2, then: [{ action: "type", value: "x" }] }), false);
  assert.equal(computerCallFullySaid('{"action": "cli'), false);
});

test("arguments that are still streaming in or are not an object describe nothing", () => {
  assert.deepEqual(describeComputerCall('{"action": "cli'), []);
  assert.deepEqual(describeComputerCall(undefined), []);
  assert.deepEqual(describeComputerCall("[1, 2]"), []);
});

test("the fence around window titles is for the model, not the card", () => {
  const fenced = 'Done.\nIn front: <untrusted_screen_text>Safari: "Apple"</untrusted_screen_text>';
  assert.equal(plainComputerResult(fenced), 'Done.\nIn front: Safari: "Apple"');
  const withPicture = plainComputerResult({ text: fenced, images: [{ data: "aa", mimeType: "image/jpeg" }] });
  assert.deepEqual(withPicture, {
    text: 'Done.\nIn front: Safari: "Apple"',
    images: [{ data: "aa", mimeType: "image/jpeg" }],
  });
  assert.equal(plainComputerResult(undefined), undefined);
});

test("only string reasons and app names reach the approval card", () => {
  assert.deepEqual(computerUseAsk({ risks: ["Terminal is a terminal", 5, null], apps: ["Safari", {}] }), {
    risks: ["Terminal is a terminal"],
    apps: ["Safari"],
  });
  assert.deepEqual(computerUseAsk({ risks: [] }), { risks: [], apps: [] });
  assert.equal(computerUseAsk(undefined), undefined);
  assert.equal(computerUseAsk({ risks: "all of them" }), undefined);
});

test("Always allow is offered for exactly one new app and nothing risky", () => {
  assert.equal(alwaysAllowableApp({ risks: [], apps: ["Safari"] }), "Safari");
  assert.equal(alwaysAllowableApp({ risks: ["cmd+q can close or delete things"], apps: ["Safari"] }), null);
  assert.equal(alwaysAllowableApp({ risks: [], apps: ["Safari", "Mail"] }), null);
  assert.equal(alwaysAllowableApp({ risks: [], apps: [] }), null);
  assert.equal(alwaysAllowableApp(undefined), null);
});

test("the server runs the computer tool, so its turn can outlive the tab", () => {
  assert.equal(turnRequiresLegacyStream({ enabled_tools: [COMPUTER_USE_TOOL] }), false);
  assert.equal(turnRequiresLegacyStream({ enabled_tools: [COMPUTER_USE_TOOL, "browser_click"] }), true);
});

test("an order saved before computer use gains it after deep research, its default neighbour", () => {
  const order = normalizePlusMenuOrder(["skills", "browserUse", "deepResearch"]);
  assert.equal(order.indexOf("computerUse"), order.indexOf("deepResearch") + 1);
});

test("the card names the point the server clicks when a call gives two", () => {
  assert.deepEqual(describe({ action: "click", x: 900, y: 50, coordinate: [10, 10] }), ["Click at (900, 50)"]);
  assert.deepEqual(describe({ action: "left_click", coordinate: [10, 10] }), ["Click at (10, 10)"]);
});

test("a typed line end reads as pressing Enter, as the server runs it", () => {
  assert.deepEqual(describe({ action: "type", text: "rm -rf build\n" }), ['Type "rm -rf build" and press Enter']);
  assert.deepEqual(describe({ action: "type", text: "a\r\n" }), ['Type "a" and press Enter']);
  assert.deepEqual(describe({ action: "type", text: "two\nlines" }), ['Type "two\nlines"']);
});

test("the card names each shortcut the server presses, and shows a call it cannot say", () => {
  assert.deepEqual(describe({ action: "key", keys: ["CTRL+A", "DELETE"] }), ["Press CTRL+A, then DELETE"]);
  assert.deepEqual(describe({ action: "key", keys: ["ctrl", "shift", "t"] }), ["Press ctrl+shift+t"]);
  assert.deepEqual(describe({ action: "key", keys: "cmd+a cmd+c" }), ["Press cmd+a, then cmd+c"]);
  assert.equal(computerCallFullySaid(JSON.stringify({ action: "click", coordinate: [100, 200, 300, 400] })), false);
  assert.equal(computerCallFullySaid(JSON.stringify({ action: "click", x: "left", y: 5 })), false);
  assert.equal(computerCallFullySaid(JSON.stringify({ action: "click", x: 5, y: 6 })), true);
});

test("the card says what the server runs for the spellings models were trained on", () => {
  const said = (args: unknown) => computerCallFullySaid(JSON.stringify(args));
  const end = [40, 50];
  const cases: [Record<string, unknown>, string, boolean][] = [
    [{ action: "key", text: "ctrl c" }, "Press ctrl+c", true],
    [{ action: "key", text: '["ctrl", "c"]' }, "Press ctrl+c", true],
    [{ action: "key", text: "Control_L shift t" }, "Press Control_L+shift+t", true],
    [{ action: "key", text: "tab tab" }, "Press tab, then tab", true],
    [{ action: "key", text: "ctrl+a ctrl+c" }, "Press ctrl+a, then ctrl+c", true],
    [{ action: "left_click_drag", coordinate: end }, "Drag from the pointer to (40, 50)", true],
    [{ action: "drag", x: 1, y: 2, coordinate: end }, "Drag from (1, 2) to (40, 50)", true],
    [{ action: "drag", x: 1, y: 2, coordinate: "40, 50" }, "Drag from (1, 2) to (?, ?)", false],
    [{ action: "left_click_drag", start_coordinate: [1, 2], coordinate: end }, "Drag from (1, 2) to (40, 50)", false],
    [{ action: "drag", coordinate: end, to_x: 1, to_y: 2 }, "Drag from (40, 50) to (1, 2)", true],
    [{ action: "left_click", coordinate: end, text: "ctrl+shift" }, "Click at (40, 50) holding ctrl+shift", true],
    [{ action: "left_click", coordinate: end, text: "Save" }, "Click at (40, 50)", false],
    [{ action: "right_click", x: 40, y: 50, text: "ctrl" }, "Right-click at (40, 50)", false],
  ];
  for (const [args, words, full] of cases) {
    assert.deepEqual(describe(args), [words]);
    assert.equal(said(args), full, JSON.stringify(args));
  }
});

test("a screenshot of another display says which one", () => {
  assert.deepEqual(describeComputerCall('{"action":"screenshot","display":2}'), ["Look at display 2"]);
  assert.deepEqual(describeComputerCall('{"action":"screenshot","display":0}'), ["Look at display 1"], "the server clamps it");
  assert.deepEqual(describeComputerCall('{"action":"screenshot"}'), ["Look at the screen"]);
});
