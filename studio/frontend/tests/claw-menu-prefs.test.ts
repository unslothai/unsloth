// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
installLocalStorageFake();
const { AGENT_MENU_ORDER, agentMenuAtDefaults, normalizeAgentMenuOrder, useAgentMenuPrefsStore } = await import(
  "../src/features/claw/menu-prefs-store.ts"
);
const { usePlusMenuPrefsStore } = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");

test("the agent's menu is edited apart from Chat's and resets to its own default", () => {
  const chat = usePlusMenuPrefsStore.getState();
  const menu = useAgentMenuPrefsStore.getState();
  assert.equal(agentMenuAtDefaults(menu), true);
  menu.togglePin("commands");
  menu.setWidthPercent(10);
  menu.renameHeading("heading:tools", "Mine");
  menu.addHeading();
  const next = useAgentMenuPrefsStore.getState();
  assert.equal(next.pins.commands, false);
  assert.equal(next.widthPercent, 40);
  assert.equal(next.headingLabels["heading:tools"], "Mine");
  assert.equal(next.order.length, AGENT_MENU_ORDER.length + 1);
  assert.equal(agentMenuAtDefaults(next), false);
  assert.deepEqual(usePlusMenuPrefsStore.getState(), chat);
  next.resetMenu();
  assert.equal(agentMenuAtDefaults(useAgentMenuPrefsStore.getState()), true);
});

test("a saved order drops unknown rows, keeps removed headings out and slots in new rows", () => {
  const saved = AGENT_MENU_ORDER.filter((id) => id !== "skills" && id !== "heading:add");
  const order = normalizeAgentMenuOrder(["compareChat", ...saved, "library"]);
  assert.deepEqual(order, AGENT_MENU_ORDER.filter((id) => id !== "heading:add"));
  assert.deepEqual(normalizeAgentMenuOrder("junk"), AGENT_MENU_ORDER);
});
