// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";
import type { ConnectedImageModel } from "../src/features/images/lib/connected-models.ts";

registerBundlerResolver();
installLocalStorageFake();
const {
  connectedChoiceValues,
  connectedConditioning,
  connectedModelId,
  connectionForRestore,
  connectionOptionsField,
  findConnectedModel,
} = await import("../src/features/images/lib/connected-models.ts");
const { fitSize, sizeLimitsFrom } = await import("../src/features/images/image-size.ts");

const gpt: ConnectedImageModel = {
  provider_id: "p1",
  provider_name: "OpenAI",
  provider_type: "openai",
  id: "gpt-image-2.6-flare",
  label: "GPT Image",
  note: "",
  max_images: 10,
  max_inputs: 16,
  choices: [{ field: "quality", label: "Quality", options: ["auto", "low", "high"], default: "auto" }],
  size_limits: { multiple: 16, max_side: 3840, max_pixels: 8_294_400 },
};
const nano: ConnectedImageModel = { ...gpt, provider_id: "p2", id: "gemini-nano-banana-3", choices: [], size_limits: null };

test("a picker id finds its model on its own connection only", () => {
  assert.equal(findConnectedModel([gpt, nano], connectedModelId(nano)), nano);
  assert.equal(findConnectedModel([gpt], connectedModelId({ ...gpt, provider_id: "other" })), null);
});

test("a restored picture never moves to another account's connection", () => {
  const second = { ...gpt, provider_id: "p9" };
  const both = [gpt, second];
  assert.equal(connectionForRestore(both, { model: gpt.id, provider_id: "p9" }, connectedModelId(gpt)), second);
  assert.equal(connectionForRestore([gpt], { model: gpt.id, provider_id: "p9" }, null), null);
  assert.equal(connectionForRestore(both, { model: gpt.id }, connectedModelId(second)), second);
  assert.equal(connectionForRestore(both, { model: gpt.id }, null), null);
  assert.equal(connectionForRestore([gpt], { model: gpt.id }, null), gpt);
  assert.equal(connectionForRestore([gpt], { model: gpt.id, provider_id: "elsewhere" }, null, true), gpt);
  assert.equal(connectionForRestore(both, { model: gpt.id, provider_id: "p9" }, null, true), second);
});

test("only settings changed from the model's defaults are sent, and unknown values fall back", () => {
  assert.deepEqual(connectionOptionsField(gpt, {}), {});
  assert.deepEqual(connectionOptionsField(gpt, { quality: "high", resolution: "4K" }), {
    connection_options: { quality: "high" },
  });
  assert.deepEqual(connectedChoiceValues(gpt, { quality: "ultra" }), { quality: "auto" });
});

test("a provider's smallest size grows a smaller one in shape", () => {
  const limits = sizeLimitsFrom(connectedConditioning({ ...gpt, size_limits: { ...gpt.size_limits!, min_pixels: 655_360 } }));
  assert.deepEqual(fitSize(1024, 1024, limits), { width: 1024, height: 1024 });
  const wide = fitSize(640, 320, limits);
  assert.ok(wide.width * wide.height >= 655_360 && Math.abs(wide.width / wide.height - 2) < 0.05);
});

test("the price note says who charges, never whose account pays: a member draws on the owner's connection", () => {
  const source = readFileSync(new URL("../src/features/images/lib/connected-models.ts", import.meta.url), "utf8");
  assert.doesNotMatch(source, /your account/);
  assert.match(source, /which charges for each image\./);
});
