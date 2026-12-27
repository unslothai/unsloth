// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { en } from "../src/i18n/locales/en.ts";
import { enText } from "./helpers/en-text.ts";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const CONFIG_PAGE = readFileSync(
  path.join(
    HERE,
    "..",
    "src/features/model-picker/components/model-config-page.tsx",
  ),
  "utf8",
);

function bodyOf(name: string): string {
  const start = CONFIG_PAGE.indexOf(`function ${name}(`);
  assert.notEqual(start, -1, `missing ${name}`);
  const next = CONFIG_PAGE.indexOf("\nfunction ", start + 1);
  return CONFIG_PAGE.slice(start, next === -1 ? undefined : next);
}

test("the save status covers every Remember state and is always rendered", () => {
  for (const [key, label] of [
    ["savedForModel", "Saved for this model"],
    ["unsaved", "Unsaved changes"],
    ["willForget", "Saved settings will be forgotten"],
    ["usingDefault", "Using the default settings"],
  ]) {
    const full = `modelConfigPage.saveStatus.${key}`;
    assert.ok(CONFIG_PAGE.includes(`"${full}"`), `missing status: ${label}`);
    assert.equal(enText(full), label);
  }
  const statuses = Object.values(en.modelConfigPage.saveStatus) as string[];
  for (const label of ["Not saved yet", "Not remembered for this model"]) {
    assert.ok(!statuses.includes(label), `redundant status: ${label}`);
  }
  // Mounted on demand it would push Load down under the cursor on the click that saves.
  assert.match(CONFIG_PAGE, /\{saveStatus\}/);
  assert.doesNotMatch(CONFIG_PAGE, /saveStatus &&/);
});

test("the status compares what Save would store against the stored record", () => {
  assert.match(
    CONFIG_PAGE,
    /runtimeChoiceForUiComparison\(\s*normalizePerModelConfig\(storedSpeculativeAuto\(runtimeConfig, targetIsMlx\)\),\s*\),\s*runtimeChoiceForUiComparison\(storedRecord\.config\)/,
  );
  assert.match(
    CONFIG_PAGE,
    /addEventListener\(PER_MODEL_CONFIG_UPDATED_EVENT, bump\)/,
  );
});

test("a Load on Default forgets only settings that were remembered", () => {
  const persist = CONFIG_PAGE.slice(
    CONFIG_PAGE.indexOf("const persistConfig = "),
    CONFIG_PAGE.indexOf("const finishPersist = "),
  );
  assert.match(persist, /keep = selectedSet !== null\) =>/);
  assert.match(persist, /const persistence = runSettingsPersistenceMode\(normalized, keep, savedRemember\);/);
  assert.match(
    persist,
    /: forgets\s*\?\s*deletePerModelConfig\(configId, target\.ggufVariant\)\s*:\s*persistence !== \"refuse\";/,
  );
  assert.match(persist, /saved &&\s*\(retain \|\| forgets\) &&/);
});

test("a fresh editor adopts the server row when nothing changed in flight", () => {
  // Identity check refused every row: fallback and primed draft are distinct objects.
  assert.match(
    CONFIG_PAGE,
    /!isModelConfigDraftEdited\(draftKey\) &&\s*perModelConfigsEqual\(configRef\.current, configAtStart\) &&/,
  );
  assert.doesNotMatch(CONFIG_PAGE, /configRef\.current === configAtStart/);
});

test("Reasoning Budget shows unlimited as a blank box", () => {
  assert.match(
    CONFIG_PAGE,
    /value=\{config\.reasoningBudget === -1 \? "" : config\.reasoningBudget\}/,
  );
});

test("GGUF Advanced rows sit in titled groups, the llama-server ones hidden for diffusion", () => {
  const gguf = bodyOf("GgufAdvancedSettings");
  const order = ["memory", "speed", "output", "server"].map((title) =>
    gguf.indexOf(`<AdvancedGroup title={t("modelConfigPage.groups.${title}")}>`),
  );
  assert.deepEqual(
    ["memory", "speed", "output", "server"].map((title) =>
      enText(`modelConfigPage.groups.${title}`),
    ),
    ["Memory", "Speed", "Output", "Server"],
  );
  assert.ok(
    order.every((at) => at !== -1),
    "a group is missing",
  );
  assert.deepEqual(
    [...order].sort((a, b) => a - b),
    order,
  );
  const server = gguf.slice(order[3] - 40, order[3]);
  assert.match(server, /!isDiffusion && \(\s*$/);
  assert.ok(
    gguf.indexOf("<ExtraArgsRow") > order[3],
    "extra args left the Server group",
  );
});

test("the overrides read waits for this model's queued writes", () => {
  const overrides = readFileSync(
    path.join(HERE, "..", "src/features/model-picker/api/model-overrides.ts"),
    "utf8",
  );
  const fetchBody = overrides.slice(
    overrides.indexOf("export async function fetchLoadModelOverride("),
    overrides.indexOf("export async function fetchLoadExtraArgs("),
  );
  const waits = fetchBody.indexOf("writesByKey");
  assert.notEqual(waits, -1, "the read no longer waits on writesByKey");
  assert.ok(
    waits < fetchBody.indexOf("authFetch("),
    "the read starts before the writes settle",
  );
});
