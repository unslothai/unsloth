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
  connectionToOpen,
  connectionOptionsField,
  findConnectedModel,
  keptWhileChecking,
  lostComputer,
  pickUnconfirmed,
  replacedOnComputer,
  recipeForPick,
} = await import("../src/features/images/lib/connected-models.ts");
const { workflowTabsFor } = await import("../src/features/images/workflows.ts");
const { isCloudRun } = await import("../src/features/images/lib/connection-run.ts");
const { importedRecipe, recipeSettings } = await import("../src/features/images/lib/image-metadata.ts");
const { lastSeedOf } = await import("../src/features/images/lib/seed-controls.ts");
const { infoStampText } = await import("../src/features/images/lib/info-stamp.ts");
const { generateGate } = await import("../src/features/images/lib/generate-gate.ts");
const { fitSize, sizeLimitsFrom, DEFAULT_SIZE_LIMITS } = await import("../src/features/images/image-size.ts");
const { conditionedRequestFields, maxAdditionalImages } = await import("../src/features/images/edit-conditioning.ts");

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

test("import keeps the drawing computer distinct from a cloud provider", () => {
  for (const model of [office, gpt]) {
    const recipe = JSON.stringify({
      prompt: "a fox", model: model.id, model_kind: "connection",
      provider_type: model.provider_type, provider_id: model.provider_id, seed: 17,
    });
    const parsed = importedRecipe({ recipe });
    assert.ok(parsed);
    const settings = recipeSettings(parsed, { width: 512, height: 512, steps: 4, guidance: 1 });
    assert.equal(settings.model_kind, "connection");
    assert.equal(connectionForRestore([gpt, office], settings, null, true), model);
    assert.equal(isCloudRun(settings), model === gpt);
    if (model === office) assert.equal(settings.seed, 17);
  }
});

test("size, input limits and tabs follow the connected model", () => {
  const conditioning = connectedConditioning(gpt);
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
  const ready = { busy: null, presetsHydrated: true, loaded: true, canRecallModel: true, external: false };
  const gate = { ...ready, switching: false, loraReload: null, queueWaiting: false, canQueue: true };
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
});

test("Connected goes back to the last connection, even while that computer is off", () => {
  const option = (model: ConnectedImageModel) => ({ id: connectedModelId(model), providerId: model.provider_id });
  const last = connectedModelId(office);
  const swapped = { ...office, id: "unsloth/FLUX.2-klein-4B" };
  const off = { provider_id: "p3", provider_name: "Office PC", problem: "off" };
  assert.equal(connectionToOpen([option(gpt), option(swapped)], [], last), connectedModelId(swapped));
  assert.equal(connectionToOpen([option(gpt)], [off], last), last);
  assert.equal(connectionToOpen([option(gpt)], [], null), connectedModelId(gpt));
});

test("a provider's smallest size grows a smaller one in shape", () => {
  const limits = sizeLimitsFrom(connectedConditioning({ ...gpt, size_limits: { ...gpt.size_limits!, min_pixels: 655_360 } }));
  assert.deepEqual(fitSize(1024, 1024, limits), { width: 1024, height: 1024 });
  const wide = fitSize(640, 320, limits);
  assert.ok(wide.width * wide.height >= 655_360 && Math.abs(wide.width / wide.height - 2) < 0.05);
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

test("leaving another computer brings back this one's settings, also after a reload", () => {
  const [computer, now, local] = ["computer", "now", "local"];
  const pick = (over: object) =>
    recipeForPick<string>({ computer: undefined, leavesComputer: false, kept: null, now, local, ...over });
  assert.deepEqual(pick({ computer }), { apply: computer, kept: now });
  assert.deepEqual(pick({ leavesComputer: true, kept: "mine" }), { apply: "mine", kept: null });
  assert.deepEqual(pick({ leavesComputer: true }), { apply: local, kept: null });
  assert.deepEqual(pick({ computer, leavesComputer: true }), { apply: computer, kept: local });
  assert.deepEqual(pick({}), { apply: null, kept: null });
});

test("the price note says who charges, never whose account pays: a member draws on the owner's connection", () => {
  const source = readFileSync(new URL("../src/features/images/lib/connected-models.ts", import.meta.url), "utf8");
  assert.doesNotMatch(source, /your account/);
  assert.match(source, /which charges for each image\./);
});
