// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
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
  connectionToOpen,
  connectionOptionsField,
  findConnectedModel,
  keptWhileChecking,
  lostComputer,
  pickUnconfirmed,
  replacedOnComputer,
} = await import("../src/features/images/lib/connected-models.ts");
const { workflowTabsFor } = await import("../src/features/images/workflows.ts");
const { isCloudRun } = await import("../src/features/images/lib/connection-run.ts");
const { lastSeedOf } = await import("../src/features/images/lib/seed-controls.ts");
const { infoStampText } = await import("../src/features/images/lib/info-stamp.ts");
const { generateGate } = await import("../src/features/images/lib/generate-gate.ts");
const { fitSize, sizeLimitsFrom, DEFAULT_SIZE_LIMITS } = await import("../src/features/images/image-size.ts");
const { conditionedRequestFields, maxAdditionalImages } = await import("../src/features/images/edit-conditioning.ts");
const { providerSupportsBuiltinImageGeneration } = await import("../src/features/chat/provider-capabilities.ts");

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

test("GPT-6 models draw with OpenAI's own image tool", () => {
  for (const id of ["gpt-6.3-astra", "gpt-6-sol", "gpt-5.5", "chat-latest"])
    assert.equal(providerSupportsBuiltinImageGeneration("openai", id, "https://api.openai.com/v1"), true, id);
  assert.equal(providerSupportsBuiltinImageGeneration("openai", "gpt-4.1", "https://api.openai.com/v1"), false);
});

const office = {
  ...nano,
  provider_id: "p3",
  provider_type: "unsloth_studio",
  id: "unsloth/Z-Image-Turbo-GGUF",
  remote: {
    workflows: ["txt2img", "img2img", "inpaint"],
    conditioning: { max_condition_images: 4, dimension_multiple: 32, max_output_side: 1536, max_output_pixels: 1536 * 1536 },
  },
} as unknown as ConnectedImageModel;

test("size, input limits and tabs follow the connected model", () => {
  const conditioning = connectedConditioning(gpt);
  assert.equal(sizeLimitsFrom(conditioning).maxSide, 3840);
  assert.equal(maxAdditionalImages(conditioning, null), 15);
  assert.deepEqual(sizeLimitsFrom(connectedConditioning(nano)), DEFAULT_SIZE_LIMITS);
  assert.equal(sizeLimitsFrom(connectedConditioning(office)).multiple, 32);
  assert.deepEqual(workflowTabsFor(office.remote!.workflows), ["create", "transform", "inpaint"]);
  const sent = { workflow: "edit", initImage: "a", extras: ["b", ""], referenceResolution: 1024, localized: null } as const;
  const fields = conditionedRequestFields({ ...sent, extras: [...sent.extras], conditioning });
  assert.deepEqual([fields.reference_images, fields.reference_resolution], [["b"], undefined]);
});

test("a computer that went away stays picked, and Generate waits instead of running here", () => {
  const off = { provider_id: "p3", provider_name: "Office PC", problem: "It could not be reached." };
  assert.equal(lostComputer([off], connectedModelId(office)), off);
  assert.equal(lostComputer([off], connectedModelId(gpt)), null);
  const gate = {
    busy: null,
    presetsHydrated: true,
    loaded: true,
    canRecallModel: true,
    external: false,
    switching: false,
    loraReload: null,
    queueWaiting: false,
    canQueue: true,
  };
  assert.equal(generateGate(gate).disabled, false);
  assert.equal(generateGate({ ...gate, computerProblem: "Office PC cannot make images right now." }).disabled, true);
});

test("a computer being asked again keeps its model; one that answered does not", () => {
  const before = { models: [gpt, office], unreachable: [], checking: [] };
  const next = { models: [gpt], unreachable: [], checking: null };
  assert.deepEqual(keptWhileChecking(before, next, ["p3"]).models, [gpt, office]);
  assert.deepEqual(keptWhileChecking(before, next, []).models, [gpt]);
  assert.deepEqual(keptWhileChecking(before, next, ["p3", "p4"]).checking, ["p4"]);
});

test("a pick kept from before a reload waits for its connection, and only for that one", () => {
  const picked = connectedModelId(office);
  const none = { models: [], unreachable: [] };
  assert.equal(pickUnconfirmed({ ...none, checking: null }, picked), true);
  assert.equal(pickUnconfirmed({ ...none, checking: ["p3"] }, picked), true);
  assert.equal(pickUnconfirmed({ ...none, checking: ["p9"] }, picked), false);
  assert.equal(pickUnconfirmed({ ...none, models: [office], checking: null }, picked), false);
  assert.equal(pickUnconfirmed({ ...none, checking: null }, null), false);
});

test("Connected goes back to the last connection, even while that computer is off", () => {
  const option = (model: ConnectedImageModel) => ({ id: connectedModelId(model), providerId: model.provider_id });
  const last = connectedModelId(office);
  const swapped = { ...office, id: "unsloth/FLUX.2-klein-4B" };
  const off = { provider_id: "p3", provider_name: "Office PC", problem: "off" };
  assert.equal(connectionToOpen([option(gpt), option(office)], [], last), last);
  assert.equal(connectionToOpen([option(gpt), option(swapped)], [], last), connectedModelId(swapped));
  assert.equal(connectionToOpen([option(gpt)], [off], last), last);
  assert.equal(connectionToOpen([option(gpt)], [], null), connectedModelId(gpt));
  assert.equal(connectionToOpen([], [], null), null);
});

test("a provider's smallest size grows a smaller one in shape", () => {
  const limits = sizeLimitsFrom(connectedConditioning({ ...gpt, size_limits: { ...gpt.size_limits!, min_pixels: 655_360 } }));
  assert.deepEqual(fitSize(512, 512, limits), { width: 816, height: 816 });
  assert.deepEqual(fitSize(1024, 1024, limits), { width: 1024, height: 1024 });
  const wide = fitSize(640, 320, limits);
  assert.ok(wide.width * wide.height >= 655_360 && Math.abs(wide.width / wide.height - 2) < 0.05);
  assert.deepEqual(fitSize(512, 512), { width: 512, height: 512 });
});

test("a model swapped on the other computer is followed there, never to another connection", () => {
  const next = { ...office, id: "unsloth/FLUX.2-klein-4B" };
  assert.equal(replacedOnComputer([gpt, next], connectedModelId(office)), next);
  assert.equal(replacedOnComputer([gpt, office], connectedModelId(office)), null);
  assert.equal(replacedOnComputer([{ ...gpt, id: "gpt-image-3" }], connectedModelId(gpt)), null);
});

test("a picture from another computer keeps its seed; a provider's has none", () => {
  const drawn = { seed: 8, batch_seed: 7, created_at: 0, model: "unsloth/Z-Image", model_kind: "connection" };
  const remote = { ...drawn, provider_type: "unsloth_studio" };
  assert.deepEqual([isCloudRun(drawn), isCloudRun(remote)], [true, false]);
  assert.deepEqual([lastSeedOf([drawn]), lastSeedOf([remote])], [null, 7]);
  assert.match(infoStampText(remote), /Seed: 8/);
  assert.doesNotMatch(infoStampText(drawn), /Seed/);
});
