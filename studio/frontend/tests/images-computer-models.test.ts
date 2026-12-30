// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
installLocalStorageFake();
const { isLoadPick, loadChoice, loadingLine, mayUnloadNote, parseLoadChoice } = await import(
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
