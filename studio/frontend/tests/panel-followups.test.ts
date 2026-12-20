// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { taskListMarkdown } = await import("../src/features/chat/lib/task-list.ts");
const { useSelectionQuotes } = await import("../src/features/chat/quotes/selection-quotes-store.ts");
const { sendToMainChat, setMainChat } = await import("../src/features/chat/side-chat-return.ts");

const readSrc = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

test("a side chat reply joins its own chat's next message as a quote, never another chat's", () => {
  let shown = "chat-a";
  setMainChat({ chat: () => shown, composerKey: () => "item-a" });
  try {
    assert.equal(sendToMainChat("chat-a", "  The answer is 42.  "), true);
    assert.deepEqual(
      useSelectionQuotes.getState().byThread["item-a"]?.map((quote) => quote.text),
      ["The answer is 42."],
    );
    shown = "chat-b";
    assert.equal(sendToMainChat("chat-a", "Late reply"), false);
    assert.equal(sendToMainChat("chat-b", "   "), false);
    assert.equal(useSelectionQuotes.getState().byThread["item-a"]?.length, 1);
  } finally {
    setMainChat(null);
    useSelectionQuotes.getState().clear("item-a");
  }
  assert.equal(sendToMainChat("chat-a", "No main chat"), false);
});

test("the side chat's replies get the button, and the main chat's bridge is what receives them", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /\{inSideChat && <SendToMainChatButton \/>\}/);
  const side = readSrc("features/chat/components/side-chat.tsx");
  assert.match(side, /composerKey: \(\) => aui\.threadListItem\(\)\.getState\(\)\.id/);
  assert.match(side, /<SideChatOriginContext\.Provider value=\{origin\}>/);
});

test("the plan copies and saves as Markdown task items", () => {
  assert.equal(
    taskListMarkdown(
      [
        { step: "Load the data", status: "completed" },
        { step: "Fit the\nmodel", status: "in_progress" },
        { step: "Report", status: "pending" },
      ],
      "Plan",
    ),
    "# Plan\n\n- [x] Load the data\n- [ ] Fit the model\n- [ ] Report\n",
  );
  const panel = readSrc("features/chat/components/task-list.tsx");
  assert.match(panel, /actions=\{<PlanActions items=\{items\} \/>\}/);
  assert.match(panel, /downloadFile\(markdown\(\), "plan\.md", "text\/markdown;charset=utf-8"\)/);
});

test("deep research opens in the panel on start only while the new tab's switch is on", () => {
  const store = readSrc("features/chat/stores/research-run-store.ts");
  assert.match(
    store,
    /if \(usePanelPrefs\.getState\(\)\.openResearchOnStart\) \{\s*useResearchRunStore\.getState\(\)\.openPanel\(run\.id\);/,
  );
  // A click on the run's card still opens it with the switch off.
  assert.match(store, /export function openResearchRun\(run: ResearchRun\): void \{[\s\S]*?state\.openPanel\(run\.id\);/);
  const prefs = readSrc("features/browser/panel-prefs.ts");
  assert.match(prefs, /openResearchOnStart: true,/);
  assert.match(readSrc("features/browser/new-tab-page.tsx"), /<OpenResearchToggle \/>/);
});
