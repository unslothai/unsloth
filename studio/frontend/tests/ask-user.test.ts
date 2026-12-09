// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  askUserChosen,
  askUserOptions,
  askUserShown,
} from "../src/features/chat/utils/ask-user.ts";

test("options are normalized like the backend does", () => {
  assert.deepEqual(askUserOptions(["React", "react", " Vue "]), [
    "React",
    "Vue",
  ]);
  assert.deepEqual(askUserOptions('["A", "B"]'), ["A", "B"]);
  assert.deepEqual(askUserOptions("1. Yes\n2. No"), ["Yes", "No"]);
  assert.deepEqual(askUserOptions("Small | Large"), ["Small", "Large"]);
  assert.deepEqual(
    askUserOptions([{ label: "X" }, { text: "Y" }, null, true]),
    ["X", "Y"],
  );
  assert.deepEqual(askUserOptions(["a", "b", "c", "d", "e"]), [
    "a",
    "b",
    "c",
    "d",
  ]);
  assert.deepEqual(askUserOptions(7), []);
  assert.deepEqual(askUserOptions(undefined), []);
});

test("only a shown question is interactive", () => {
  assert.equal(askUserShown("Asked the user: Which? Options: A; B."), true);
  assert.equal(
    askUserShown("Error: ask_user needs a short question for the user."),
    false,
  );
  assert.equal(
    askUserShown(
      "Unsloth did not show this question because one was already asked.",
    ),
    false,
  );
  assert.equal(askUserShown(undefined), false);
});

test("the user's reply marks the matching option", () => {
  const options = ["React", "Vue"];
  assert.equal(askUserChosen(options, " vue "), 1);
  assert.equal(askUserChosen(options, "Something else"), -1);
  assert.equal(askUserChosen(options, null), -1);
});

test("the Settings switch decides whether the chat asks for ask_user", () => {
  const adapter = readFileSync(
    new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
    "utf8",
  );
  assert.equal(adapter.match(/\.\.\.askUserTool\(\),/g)?.length, 3);
  assert.match(
    adapter,
    /useChatPreferencesStore\.getState\(\)\.followUpQuestions\s+\? \[ASK_USER_TOOL_NAME\]\s+: \[\]/,
  );
  assert.doesNotMatch(adapter, /^\s+ASK_USER_TOOL_NAME,$/m);
});
