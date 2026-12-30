// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { preserveToRestore, reasoningChoice } from "../src/features/chat/lib/reasoning-prefix.ts";
import {
  type ContextUsageReasoningFields,
  contextUsageReasoningKey,
} from "../src/features/chat/utils/context-usage-reasoning.ts";

const choice = (
  fields: ContextUsageReasoningFields,
  style: Parameters<typeof reasoningChoice>[1] = "enable_thinking_effort",
  defaultEffort: string | null = null,
) => reasoningChoice(contextUsageReasoningKey(fields), style, defaultEffort);

test("a reply's settings read back as the option to restore and the fields to send", () => {
  assert.deepEqual(
    choice({ enable_thinking: true, reasoning_effort: "high", preserve_thinking: true }),
    {
      option: "high",
      preserve: true,
      fields: { enable_thinking: true, reasoning_effort: "high", preserve_thinking: true },
    },
  );
  assert.equal(choice({ enable_thinking: false })?.option, "off");
});

test("a plain switch reads back as on or off", () => {
  assert.equal(choice({ enable_thinking: true }, "enable_thinking")?.option, "on");
  assert.equal(choice({ enable_thinking: false }, "enable_thinking")?.option, "off");
  assert.equal(choice({}, "enable_thinking"), null);
});

test("an omitted effort ran the launch default, and is unknown without one", () => {
  assert.equal(choice({}, "reasoning_effort", "medium")?.option, "medium");
  assert.equal(choice({ reasoning_effort: "low" }, "reasoning_effort", "medium")?.option, "low");
  assert.equal(choice({}, "reasoning_effort"), null);
});

test("unusable saved settings offer nothing to restore", () => {
  for (const key of [undefined, "", "{}", "null", "[true]"]) {
    assert.equal(reasoningChoice(key, "enable_thinking_effort", "medium"), null);
  }
});

test("restoring brings back the Preserve thinking the last reply ran with", () => {
  const ran = (option: string, preserve: boolean | null) => ({
    option,
    preserve,
    fields: { enable_thinking: true, reasoning_effort: option, preserve_thinking: preserve },
  });
  assert.equal(preserveToRestore(ran("high", false), ran("high", true), false), false);
  assert.equal(preserveToRestore(ran("high", null), ran("high", false), true), true);
  assert.equal(preserveToRestore(ran("high", null), ran("high", true), false), false);
  assert.equal(preserveToRestore(ran("high", null), ran("low", false), false), false);
  assert.equal(preserveToRestore(ran("high", null), ran("low", null), false), null);
  assert.equal(preserveToRestore(ran("high", null), ran("off", false), false), null);
  assert.equal(preserveToRestore(ran("high", null), ran("off", false), true), true);
});
