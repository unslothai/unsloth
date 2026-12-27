// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { connectAppShown, connectAppTool } from "../src/features/chat/utils/connect-app.ts";
import { readSrc } from "./helpers/kit.ts";

test("the card is read from the tool's own result, never from an error", () => {
  const after = " Tell the user in one short sentence to check the card.";
  assert.deepEqual(connectAppShown(`Showed the user a card to connect Linear [linear].${after}`), { name: "Linear", entryId: "linear" });
  assert.deepEqual(connectAppShown(`Showed the user a card to connect My.App v2.${after}`), { name: "My.App v2", entryId: null });
  assert.equal(connectAppShown("Error: X is not a built-in app."), null);
});

test("connect_app is offered with apps on, or once the user asks for one", () => {
  assert.deepEqual(connectAppTool(true, true, []), ["connect_app"]);
  assert.deepEqual(connectAppTool(true, false, ["Connect Linear for me", "thanks"]), ["connect_app"]);
  assert.deepEqual(connectAppTool(true, false, ["hello"]), []);
  assert.deepEqual(connectAppTool(false, false, ["connect Linear"]), []);
});

test("a suggested server never connects by itself", () => {
  const card = readSrc("features/connectors/draft-card.tsx");
  assert.doesNotMatch(card, /useEffect\([^;]*add\(/);
  assert.match(card, /suggested \? suggestedConfig\(draft\)/);
});

test("connecting a server that is already there changes only what is new", () => {
  const source = readSrc("features/connectors/connect-draft.ts");
  // An update with nothing in it is refused, which used to read as a failed connection.
  assert.match(source, /Object\.keys\(changes\)\.length \? await updateMcpServer\(saved\.id, changes\) : saved/);
  assert.match(source, /saved\.is_enabled \|\| draft\.turned_off \? \{\} : \{ isEnabled: true \}/);
});
