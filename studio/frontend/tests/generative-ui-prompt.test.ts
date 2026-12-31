// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { runInNewContext } from "node:vm";
import {
  buildOpenUiInstructions,
  buildOpenUiPythonModule,
} from "../src/features/generative-ui/prompt.ts";
import {
  DEFAULT_GENERATIVE_UI_MODE,
  generativeUiModeInstructionFor,
  normaliseGenerativeUiMode,
} from "../src/features/generative-ui/types.ts";
import { readSrc } from "./helpers/kit.ts";

test("token counts and sends omit the interface instruction without Studio tools", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const prompts = [...adapter.matchAll(/const systemPromptWithGenerativeUi = ([^;]+);/g)];
  assert.equal(prompts.length, 2);
  for (const [, expression] of prompts) {
    for (const supportsTools of [false, true]) {
      assert.equal(runInNewContext(expression, {
        combinedSystemPrompt: "User prompt",
        runtimeState: { supportsTools },
        supportsStudioToolsForThisTurn: supportsTools,
        generativeUi: "auto",
        generativeUiOn: true,
        generativeUiIsEnabled: () => true,
        generativeUiModeInstruction: () => "Call render_openui",
        generativeUiModeInstructionFor: () => "Call render_openui",
      }), supportsTools ? "User prompt\n\nCall render_openui" : "User prompt");
    }
  }
});

test("prompt names the tool and the allow-listed components", () => {
  const prompt = buildOpenUiInstructions();
  for (const expected of [
    "render_openui",
    "OpenUI Lang",
    "Stack(",
    "BarChart(",
    "LineChart(",
    "Table(",
    "Col(",
    "MetricIndicatorInline(",
    "Progress(",
    "Slider(",
    "Select(",
    "CheckBoxGroup(",
    "Button(",
  ]) {
    assert.ok(prompt.includes(expected), `prompt is missing ${expected}`);
  }
  assert.ok(prompt.length < 18_000, `prompt grew to ${prompt.length} chars`);
  assert.ok(!prompt.includes("undefined"));
  assert.ok(!prompt.includes("ENTIRE response"));
});

test("the committed backend module matches the generated prompt", () => {
  const path = fileURLToPath(
    new URL("../../backend/core/inference/openui_prompt.py", import.meta.url),
  );
  assert.equal(
    readFileSync(path, "utf8"),
    buildOpenUiPythonModule(),
    "run `npm run gen:openui` and commit the backend prompt",
  );
});

test("generative UI is off by default and normalises unknown values", () => {
  assert.equal(DEFAULT_GENERATIVE_UI_MODE, "off");
  assert.equal(normaliseGenerativeUiMode(undefined), "off");
  assert.equal(normaliseGenerativeUiMode("nonsense"), "off");
  assert.equal(normaliseGenerativeUiMode("on_demand"), "on_demand");
  assert.equal(normaliseGenerativeUiMode("auto"), "auto");
  assert.equal(generativeUiModeInstructionFor("off"), "");
  assert.match(generativeUiModeInstructionFor("on_demand"), /explicitly asks/);
  assert.match(generativeUiModeInstructionFor("auto"), /even when the user does not/);
  assert.match(generativeUiModeInstructionFor("auto"), /ASCII art/);
});

test("prompt selects interfaces from intent and forbids ASCII substitutes", () => {
  const prompt = buildOpenUiInstructions();
  for (const expected of [
    "even when the user does not name the tool",
    "Never draw charts",
    "ASCII art",
    "definition",
    "code snippet",
    "avoid repeating the UI in prose",
    'Card\'s second argument is its variant',
    'Tag\'s icon is an Icon component',
    "Never use **",
    "Input and Select bind strings",
    "@Pow(base, exponent)",
    "$bits[0]",
    "sixth is the wrap boolean",
    "RadioItem(",
    "key results first",
    "One label per control",
    "zero-denominator branch",
    "Label calculator estimates and assumptions",
    "Do not use Query, Mutation, Image",
  ]) {
    assert.ok(prompt.includes(expected), `prompt is missing ${expected}`);
  }
});
