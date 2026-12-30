// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { chooseStarter } from "../src/features/media-catalog/starter-choice.ts";
import {
  type DownloadOffersHost,
  downloadOffersFor,
  offerTitle,
  offersOfPick,
} from "../src/features/media-catalog/download-offers.ts";
import { curatedArtifactIsOfferable } from "../src/features/model-picker/components/model-selector/host-artifact-policy.ts";
import {
  IMAGE_CATALOG,
  VIDEO_CATALOG,
  catalogToModelOptions,
  curatedRowLabelFor,
  groupForRepoId,
  rowsInOfferOrder,
} from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { type OfferKind, mediaAnswerOfPc, normalizeMediaOffers } from "../src/lib/media-offers.ts";
import { readSrc } from "./helpers/kit.ts";

const QWEN = ["qwen/qwen-image-2.1", "unsloth/qwen-image-2.1", "unsloth/qwen-image-2.1-gguf"];
const SDXL = ["stabilityai/stable-diffusion-xl-base-1.0"];
const H3 = ["minimaxai/minimax-h3", "unsloth/minimax-h3-gguf"];
const row = (offers: OfferKind[], models: string[], needs_card = false) => ({ offers, models, needs_card });
const host = (hostClass: DownloadOffersHost["hostClass"], ...rows: object[]): DownloadOffersHost => ({
  hostClass,
  mediaOffers: normalizeMediaOffers(rows),
});
const RTX = host("dense-quant", row(["fast_fp8", "gguf", "full"], [...QWEN, ...H3]), row(["full"], SDXL));
// An RTX 20 card: no torchao INT8, but Studio's own INT8 for some models.
const TURING = host("accelerated", row(["fast_fp8", "gguf", "full"], QWEN), row(["full", "gguf"], H3));
const NO_CARD = host("cpu-only", row(["gguf"], QWEN), row(["gguf"], H3, true), row(["full"], SDXL));

const told = (id: string, on: DownloadOffersHost, catalog = IMAGE_CATALOG) =>
  downloadOffersFor(id, catalog, on).map(({ title, best, note, repoId }) => [title, best, repoId, note]);

test("the builds of a model stand best for this PC first, whichever of its repositories was opened", () => {
  const fast = [
    ["Fast FP8", true, "unsloth/Qwen-Image-2.1", "The full model in 8 bits. The quickest on this card."],
    ["GGUF", false, "unsloth/Qwen-Image-2.1-GGUF", "Smaller files, usually slower on this card."],
    ["Full model, 16-bit", false, "unsloth/Qwen-Image-2.1", "The original weights. Needs the most memory."],
  ];
  for (const id of ["unsloth/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1-FP8", "unsloth/Qwen-Image-2.1-GGUF"]) {
    assert.deepEqual(told(id, RTX), fast, id);
    assert.deepEqual(told(id, TURING), fast, id);
  }
  // The compiled GGUF keeps up on this card.
  const measured = { ...RTX, slowRows: { "unsloth/qwen-image-2.1-gguf": false } };
  assert.equal(told("unsloth/Qwen-Image-2.1", measured)[1][3], "Smaller files.");
});

test("without a graphics card the GGUF is the one build, and a model without one says what it is", () => {
  assert.deepEqual(told("unsloth/Qwen-Image-2.1", NO_CARD), [["GGUF", true, "unsloth/Qwen-Image-2.1-GGUF", "Smaller files."]]);
  assert.deepEqual(told(SDXL[0], NO_CARD), [
    ["Full model, 16-bit", false, "unsloth/stable-diffusion-xl-base-1.0", "Studio has no GGUF for this model. It runs on the processor, which is slow."],
  ]);
  const [video] = downloadOffersFor("MiniMaxAI/MiniMax-H3", VIDEO_CATALOG, NO_CARD);
  assert.deepEqual([video.best, video.needsCard, video.note], [false, true, "Needs a graphics card. On this PC one clip takes several hours."]);
});

test("a GGUF that also belongs to another base of the model keeps the offers of its group", () => {
  const two = host(
    "dense-quant",
    row(["fast_fp8", "gguf", "full"], ["lightricks/ltx-2.5-diffusers", "unsloth/ltx-2.5-gguf"]),
    row(["full", "gguf"], ["lightricks/ltx-2.5", "unsloth/ltx-2.5-gguf"]),
  );
  for (const id of ["Lightricks/LTX-2.5-Diffusers", "unsloth/LTX-2.5-GGUF"])
    assert.deepEqual(told(id, two, VIDEO_CATALOG).map(([title]) => title), ["Fast FP8", "GGUF", "Full model, 16-bit"]);
});

test("another owner's copy, and a PC that is not measured yet, get no offers", () => {
  assert.deepEqual(told("someone/Qwen-Image-2.1", RTX), []);
  assert.deepEqual(told("unsloth/Qwen-Image-2.1", { hostClass: "accelerated", mediaOffers: null }), []);
});

test("the picked file, the 16-bit setting and other precisions find their row", () => {
  const picked = (pick: Parameters<typeof offersOfPick>[0]) => offersOfPick(pick, IMAGE_CATALOG, RTX);
  const gguf = picked({ repoId: "unsloth/Qwen-Image-2.1-GGUF", kind: "gguf", filename: "q8.gguf", quant: "Q8_0" });
  assert.equal(gguf?.picked, "gguf");
  assert.deepEqual(gguf?.offers.map(offerTitle), ["Fast FP8", "GGUF (Q8_0)", "Full model, 16-bit"]);
  const dense = { repoId: "unsloth/Qwen-Image-2.1", kind: "pipeline" };
  assert.equal(picked(dense)?.picked, "fast_fp8");
  assert.equal(picked({ ...dense, precision: "none" })?.picked, "full");
  assert.equal(picked({ ...dense, precision: "nvfp4" }), null);
  assert.equal(picked({ repoId: "unsloth/Z-Image-Turbo-unsloth-bnb-4bit", kind: "pipeline" }), null);
  // A GGUF Studio does not list is its own only offer, so its engine can still be chosen.
  assert.deepEqual(picked({ repoId: "me/x-GGUF", kind: "gguf", filename: "x.gguf", quant: "Q4" })?.offers.map(offerTitle), ["GGUF (Q4)"]);
});

test("the lists name and order their rows by the same offers", () => {
  const ids = (on: DownloadOffersHost) =>
    rowsInOfferOrder(
      catalogToModelOptions(IMAGE_CATALOG, on.hostClass, [], undefined, on.mediaOffers),
      IMAGE_CATALOG,
      on.mediaOffers,
    )
      .map((o) => o.id)
      .filter((id) => /Qwen-Image-2\.1(-GGUF)?$|xl-base/.test(id));
  assert.deepEqual(ids(TURING), ["unsloth/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1-GGUF", "unsloth/stable-diffusion-xl-base-1.0"]);
  assert.deepEqual(ids(NO_CARD), ["unsloth/Qwen-Image-2.1-GGUF", "unsloth/stable-diffusion-xl-base-1.0"]);
  const mac = host("gguf-only", row(["gguf", "full"], QWEN));
  assert.deepEqual(ids(mac).slice(0, 2), ["unsloth/Qwen-Image-2.1-GGUF", "unsloth/Qwen-Image-2.1"]);
  const name = (on: DownloadOffersHost) => curatedRowLabelFor("unsloth/Qwen-Image-2.1", IMAGE_CATALOG, on.hostClass, [], undefined, on.mediaOffers)?.name;
  assert.equal(name(TURING), "Qwen-Image 2.1 (Fast FP8)");
  assert.equal(name(mac), "Qwen-Image 2.1");
  const group = groupForRepoId("unsloth/Qwen-Image-2.1", IMAGE_CATALOG);
  assert.equal(curatedArtifactIsOfferable("unsloth/Qwen-Image-2.1", "torch-free", group, host("torch-free", row([], QWEN)).mediaOffers), false);
});

test("a light install lists the models that need PyTorch beside the offers it can run", () => {
  const on = host("torch-free", row(["gguf"], QWEN));
  const ids = (withPyTorchRows: boolean) =>
    catalogToModelOptions(IMAGE_CATALOG, on.hostClass, [], undefined, on.mediaOffers, withPyTorchRows).map((option) => option.id);
  assert.deepEqual([ids(false).includes("unsloth/Qwen-Image-2.1"), ids(true).includes("unsloth/Qwen-Image-2.1")], [false, true]);
  assert.ok(ids(false).includes("unsloth/Qwen-Image-2.1-GGUF"));
  const names = [on.mediaOffers, undefined].map((known) => curatedRowLabelFor("unsloth/Qwen-Image-2.1", IMAGE_CATALOG, on.hostClass, [], undefined, known)?.name);
  assert.equal(names[0], names[1], "named as it will run with PyTorch");
});

test("a start card takes the best build that fits", () => {
  const entry = {
    model: "unsloth/Qwen-Image-2.1", scope: "image", prompt: "", note: null,
    files: [
      { repoId: "unsloth/Qwen-Image-2.1", downloadBytes: 33e9, quantisedDownloadBytes: 17.3e9 },
      { repoId: "unsloth/Qwen-Image-2.1-GGUF", companionBytes: 7e9, variants: [{ quant: "Q4_K_M", filename: "q4.gguf", sizeBytes: 4e9 }] },
    ],
  };
  const choice = (on: DownloadOffersHost, gpuGb: number, denseQuantSchemes: string[]) =>
    chooseStarter(entry as never, { image: IMAGE_CATALOG, video: VIDEO_CATALOG, starters: [], settings: [] } as never, {
      ...on, budgetKnown: true, isMac: false, budget: { gpuGb, systemRamGb: 32, denseQuantSchemes },
    })?.id;
  assert.equal(choice(RTX, 24, ["int8"]), "unsloth/Qwen-Image-2.1");
  assert.equal(choice(NO_CARD, 0, []), "unsloth/Qwen-Image-2.1-GGUF");
});

test("a start card keeps the FP8 repository of a model whose offers do not name it", () => {
  const entry = {
    model: "nvidia/Cosmos3-Nano",
    scope: "video",
    files: [
      { repoId: "nvidia/Cosmos3-Nano-FP8", downloadBytes: 21.1e9 },
      { repoId: "nvidia/Cosmos3-Nano", downloadBytes: 35e9 },
    ],
  };
  const choice = chooseStarter(entry as never, { image: IMAGE_CATALOG, video: VIDEO_CATALOG, starters: [], settings: [] } as never, {
    ...host("dense-quant", row(["full"], ["nvidia/cosmos3-nano"])),
    budgetKnown: true,
    isMac: false,
    budget: { gpuGb: 24, systemRamGb: 32, denseQuantSchemes: ["int8"] },
  });
  assert.equal(choice?.id, "nvidia/Cosmos3-Nano-FP8");
});

test("the last answer for the same PC stands in until Studio has measured it again", () => {
  const store = new Map<string, string>();
  (globalThis as { localStorage?: unknown }).localStorage = {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => void store.set(key, value),
  };
  const raw = [row(["gguf"], QWEN)];
  const slow = { "unsloth/a-gguf": false };
  assert.equal(mediaAnswerOfPc(null, {}, "pc").offers, null);
  const known = mediaAnswerOfPc(raw, slow, "pc");
  assert.equal(mediaAnswerOfPc(structuredClone(raw), { ...slow }, "pc"), known, "equal input, same object");
  // Not measured yet: the order and the "(Slow)" marks of the last answer.
  assert.equal(mediaAnswerOfPc(null, {}, "pc"), known);
  assert.deepEqual(JSON.parse(store.get("unsloth:media-offers") as string), { pc: "pc", raw, slowRows: slow });
  assert.deepEqual(mediaAnswerOfPc(null, slow, "another card"), { offers: null, slowRows: slow });
});

test("an open list keeps its order and names", () => {
  assert.match(readSrc("features/model-picker/components/model-selector/pickers.tsx"), /useMediaHost\(mediaCard, open\)/);
  for (const page of ["images/images-page.tsx", "video/video-page.tsx"])
    assert.match(readSrc(`features/${page}`), /useMediaHost\(mediaCard, selectorOpen\)/);
});

test("a model without a build for this PC stays listed as the host decides", () => {
  const ids = (offers: ReturnType<typeof normalizeMediaOffers>) =>
    catalogToModelOptions(IMAGE_CATALOG, "cpu-only", [], undefined, offers).map((o) => o.id);
  const none = ["hunyuanvideo-community/hunyuanimage-2.1-diffusers", "unsloth/hidream-i1-full"];
  assert.deepEqual(ids(normalizeMediaOffers([row([], none)])), ids(null));
});
