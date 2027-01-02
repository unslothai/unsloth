// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
installLocalStorageFake();
const { computerRows, findOffer, isLoadPick, loadChoice, loadingLine, mayUnloadNote, parseLoadChoice } = await import(
  "../src/features/images/lib/computer-models.ts"
);
const { buildExternalModelId } = await import("../src/features/chat/external-providers.ts");

const load = {
  load_id: "a1",
  provider_id: "p3",
  model: "unsloth/Z-Image-Turbo-GGUF:z-image::Q4.gguf",
  label: "Z-Image-Turbo Q4",
  phase: "loading" as const,
  fraction: null,
  message: null,
  error: null,
};

test("a model to load keeps its computer and its exact id, and is no picked model", () => {
  assert.deepEqual(parseLoadChoice(loadChoice(load.provider_id, load.model)), {
    providerId: "p3",
    modelId: load.model,
  });
  assert.equal(parseLoadChoice(buildExternalModelId("p3", load.model)), null);
  assert.equal(parseLoadChoice("local"), null);
});

test("the menu says what a load there can unload, before the pick", () => {
  assert.equal(mayUnloadNote([]), null);
  assert.equal(
    mayUnloadNote([{ kind: "image", model: "FLUX.2" }, { kind: "video", model: "" }, { kind: "audio", model: "Orpheus" }, { kind: "chat", model: "Qwen3-8B" }]),
    "Loading a model there can unload the image model FLUX.2, its video model, the audio model Orpheus and the chat model Qwen3-8B.",
  );
});

test("the line under Run on follows the load", () => {
  assert.equal(loadingLine(load, "Office PC"), "Loading Z-Image-Turbo Q4 on Office PC…");
  assert.equal(loadingLine({ ...load, fraction: 0.426 }, "Office PC"), "Loading Z-Image-Turbo Q4 on Office PC… 43%");
  assert.equal(loadingLine({ ...load, message: "Waiting for Office PC to answer…" }, "x"), "Waiting for Office PC to answer…");
});

test("only the pick a load was started for waits for it", () => {
  assert.equal(isLoadPick(load, buildExternalModelId("p3", load.model)), true);
  assert.equal(isLoadPick(load, buildExternalModelId("p3", "another")), false);
  assert.equal(isLoadPick(load, null), false);
  assert.equal(isLoadPick(null, buildExternalModelId("p3", load.model)), false);
});

test("while its model loads, the page neither draws nor switches the pick by itself", () => {
  const page = readFileSync(new URL("../src/features/images/images-page.tsx", import.meta.url), "utf8");
  assert.match(page, /const computerProblem = loadsPick\s*\?/);
  assert.match(page, /busy === null && loadKnown && !loadsPick \? replacedOnComputer/);
  assert.match(page, /externalModelId !== null &&\s*loadKnown &&\s*!loadsPick &&/);
});

const office = { provider_id: "p3", provider_name: "Office PC" };
const downloaded = [{ ...office, models: [{ id: load.model, label: load.label }, { id: "b", label: "B" }], may_unload: [{ kind: "chat", model: "Qwen3-8B" }] }];

test("the model list offers what Run on offers, under the name of the computer", () => {
  const off = { ...office, problem: "No image model is loaded there." };
  const [note, ...rows] = computerRows([off], downloaded);
  assert.equal(note.text, "Loading a model there can unload the chat model Qwen3-8B.");
  assert.deepEqual(rows.map((row) => [row.name, row.providerName, row.mark]), [
    [load.label, "Office PC", "Load there"],
    ["B", "Office PC", "Load there"],
  ]);
  const choice = parseLoadChoice(rows[0].id);
  assert.ok(choice);
  assert.deepEqual(findOffer(downloaded, choice), { id: load.model, label: load.label });
  assert.equal(findOffer(null, choice), undefined);
});

test("a computer that offers nothing says why, in its own words when it has some", () => {
  const off = { ...office, problem: "It is off." };
  assert.deepEqual(computerRows([off], null).map((row) => row.text), ["It is off."]);
  const several = [{ ...office, models: [], may_unload: [], problem: "Several accounts use Unsloth there." }];
  assert.deepEqual(computerRows([off], several).map((row) => row.text), ["Several accounts use Unsloth there."]);
  assert.deepEqual(computerRows([], several), []);
});

test("a row that is only text is neither picked nor reached by the keyboard", () => {
  const pickers = readFileSync(new URL("../src/features/model-picker/components/model-selector/pickers.tsx", import.meta.url), "utf8");
  assert.match(pickers, /if \(model\.text\) \{\s*return \(\s*<p /);
  assert.match(pickers, /\.filter\(\(model\) => !model\.text\)/);
});
