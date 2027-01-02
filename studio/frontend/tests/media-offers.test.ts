// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import type { FunctionComponent } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";

import { chooseStarter } from "../src/features/media-catalog/starter-choice.ts";
import {
  type DownloadOffer,
  type DownloadOffersHost,
  bestOffer,
  downloadOffersFor,
  modelFiles,
  noteForSize,
  offerRows,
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
import { loadWithStubs } from "./helpers/module-stubs.ts";

const QWEN = ["qwen/qwen-image-2.1", "unsloth/qwen-image-2.1", "unsloth/qwen-image-2.1-gguf"];
const SDXL = ["stabilityai/stable-diffusion-xl-base-1.0"];
const H3 = ["minimaxai/minimax-h3", "unsloth/minimax-h3-gguf"];
const row = (offers: OfferKind[], models: string[], needs_card = false) => ({ offers, models, needs_card });
const in8Bits = (offers: OfferKind[], models: string[]) => ({ ...row(offers, models), full_in_8_bits: true });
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

test("a GGUF that is listed apart from its model is still one of its builds", () => {
  const ids = ["wan-ai/wan2.2-ti2v-5b-diffusers", "unsloth/wan2.2-ti2v-5b-gguf"];
  for (const id of ["Wan-AI/Wan2.2-TI2V-5B-Diffusers", "unsloth/Wan2.2-TI2V-5B-GGUF"]) {
    const builds = (...offers: OfferKind[]) => told(id, host("accelerated", row(offers, ids)), VIDEO_CATALOG).map(([title, best, repo]) => [title, best, repo]);
    const gguf = ["GGUF", true, "unsloth/Wan2.2-TI2V-5B-GGUF"];
    assert.deepEqual(builds("gguf", "full"), [gguf, ["Full model, 16-bit", false, "Wan-AI/Wan2.2-TI2V-5B-Diffusers"]]);
    assert.deepEqual(builds("gguf"), [gguf]);
  }
});

test("each model of a group has its own offers", () => {
  const on = host("dense-quant", row(["fast_fp8", "full"], ["hidream-ai/hidream-i1-full"]), in8Bits(["full"], ["hidream-ai/hidream-i1-dev", "unsloth/hidream-i1-dev"]));
  const name = (id: string) => curatedRowLabelFor(id, IMAGE_CATALOG, on.hostClass, ["int8"], undefined, on.mediaOffers)?.name;
  assert.deepEqual([name("unsloth/HiDream-I1-Full"), name("unsloth/HiDream-I1-Dev")], ["HiDream I1 (Fast FP8)", "HiDream I1 (Dev (distilled))"]);
  const titles = (id: string) => downloadOffersFor(id, IMAGE_CATALOG, on).map(({ title }) => title);
  assert.deepEqual([titles("unsloth/HiDream-I1-Full"), titles("unsloth/HiDream-I1-Dev")], [["Fast FP8", "Full model, 16-bit"], ["Full model, 16-bit"]]);
});

test("a 16-bit download that runs in 8 bits is not called Fast FP8, and stays the best where it leads", () => {
  const on = host("dense-quant", in8Bits(["full", "gguf"], ["qwen/qwen-image-edit-2511", "unsloth/qwen-image-edit-2511-gguf"]));
  const id = "unsloth/Qwen-Image-Edit-2511-GGUF";
  const [full, gguf] = downloadOffersFor(id, IMAGE_CATALOG, on);
  assert.deepEqual([full.title, full.best, gguf.title, gguf.best], ["Full model, 16-bit", true, "GGUF", false]);
  assert.match(full.note, /turns them into Fast FP8/);
  assert.equal(full.precision, undefined, "taking it keeps Auto");
  const [byHand] = offersOfPick({ repoId: full.repoId, kind: "pipeline", precision: "none" }, IMAGE_CATALOG, on)?.offers ?? [];
  assert.deepEqual([byHand.best, byHand.precision, /Fast FP8/.test(byHand.note)], [false, "none", false]);
  assert.equal(downloadOffersFor("unsloth/Qwen-Image-2.1", IMAGE_CATALOG, RTX)[2].precision, "none");
  assert.equal(downloadOffersFor(SDXL[0], IMAGE_CATALOG, RTX)[0].precision, undefined, "the only row loads as its list row does");
});

test("two rows that fetch the same files are one, named after them", () => {
  const offers = downloadOffersFor("unsloth/Qwen-Image-2.1", IMAGE_CATALOG, RTX);
  const rows = (files: Partial<Record<DownloadOffer["kind"], string>>, picked: OfferKind) =>
    offerRows(offers, ({ kind }) => files[kind] ?? null, picked).map(({ kind, title }) => [kind, title]);
  const all = [["fast_fp8", "Fast FP8"], ["gguf", "GGUF"], ["full", "Full model, 16-bit"]];
  assert.deepEqual(rows({ fast_fp8: "a", full: "b" }, "gguf"), all);
  assert.deepEqual(rows({}, "gguf"), all, "nothing left to fetch, or not planned yet");
  assert.deepEqual(rows({ fast_fp8: "a", full: "a" }, "fast_fp8"), [["fast_fp8", "Full model, 16-bit"], ["gguf", "GGUF"]]);
  assert.deepEqual(rows({ fast_fp8: "a", full: "a" }, "full"), [["gguf", "GGUF"], ["full", "Full model, 16-bit"]]);
});

test("the window shows that name also once the plans are there", () => {
  const offers = downloadOffersFor("unsloth/Qwen-Image-2.1", IMAGE_CATALOG, RTX);
  // Auto fetches the text encoder in 8 bits also where it takes the 16-bit model.
  const planOf = (offer: DownloadOffer, repo_id: string) => ({
    offer: { ...offer, quant: offer.kind === "gguf" ? "Q4_K_M" : undefined },
    plan: { entries: [{ repo_id, files: ["transformer/a", offer.kind === "full" ? "text_encoder/b" : "text_encoder-FP8"] }] },
    entries: [{ bytes: 1 }],
  });
  const [fast, gguf, full] = offers;
  const answers = { fast_fp8: planOf(fast, "same"), gguf: planOf(gguf, "gguf"), full: planOf(full, "same") };
  const { DownloadOffers } = loadWithStubs<{ DownloadOffers: FunctionComponent<Record<string, unknown>> }>(
    new URL("../src/components/download-offers.tsx", import.meta.url),
    {
      react: React,
      "react/jsx-runtime": jsxRuntime,
      "@/lib/utils": { cn: () => "" },
      "@/features/media-catalog": { FAST_FP8: "Fast FP8", bestOffer, modelFiles, noteForSize, offerRows, offerTitle, planSize: () => "1 GB", refused: () => false },
    },
  );
  for (const kind of ["fast_fp8", "gguf", "full"]) {
    const html = renderToStaticMarkup(React.createElement(DownloadOffers, { offers, state: { answers, kind } }));
    assert.doesNotMatch(html, /Fast FP8/, kind);
    assert.match(html, /Full model, 16-bit/, kind);
    assert.match(html, /GGUF \(Q4_K_M\)/, kind);
  }
});

test("an 8-bit model file is another model than the 16-bit one", () => {
  const plan = (...files: string[]) => modelFiles([{ repo_id: "r", files: ["model_index.json", ...files] }]);
  assert.notEqual(plan("m-INT8.pt", "m-text_encoder-FP8.safetensors"), plan("transformer/m.safetensors", "text_encoder/t.safetensors"));
  assert.equal(plan("transformer/m.safetensors", "m-text_encoder-FP8.safetensors"), plan("transformer/m.safetensors", "text_encoder/t.safetensors"));
});

test("a single file is not promised 8 bits, also where its group has a pipeline", () => {
  const on = host("dense-quant", in8Bits(["full", "gguf"], ["lightricks/ltx-2.5"]), row(["fast_fp8", "gguf", "full"], ["lightricks/ltx-2.5-diffusers"]));
  assert.deepEqual(told("Lightricks/LTX-2.5", on, VIDEO_CATALOG).map(([title, best, repo]) => [title, best, repo]), [
    ["GGUF", true, "unsloth/LTX-2.5-GGUF"],
    ["Full model, 16-bit", false, "Lightricks/LTX-2.5"],
  ]);
  assert.doesNotMatch(String(told("Lightricks/LTX-2.5", on, VIDEO_CATALOG)[1][3]), /Fast FP8/);
});

test("the GGUF of a GTX 10 leads, is the best and is not called slow", () => {
  const gtx = host("accelerated", { ...row(["gguf", "full"], QWEN), weigh_engines: true });
  const [gguf, full] = downloadOffersFor("unsloth/Qwen-Image-2.1", IMAGE_CATALOG, gtx);
  assert.deepEqual([gguf.kind, gguf.best, gguf.note, full.best], ["gguf", true, "Smaller files.", false]);
  assert.deepEqual([gguf.weighEngines, full.weighEngines], [true, false]);
  const name = (on: DownloadOffersHost) =>
    curatedRowLabelFor("unsloth/Qwen-Image-2.1-GGUF", IMAGE_CATALOG, on.hostClass, [], undefined, on.mediaOffers)?.name;
  assert.deepEqual([name(gtx), name(TURING)].map((n) => /Slow/.test(n ?? "")), [false, true]);
  const [, fast] = told("unsloth/Qwen-Image-2.1", host("accelerated", row(["gguf", "fast_fp8", "full"], QWEN)));
  assert.deepEqual([fast[0], fast[1], fast[3]], ["Fast FP8", false, "The full model in 8 bits."]);
});

test("the next build is the best one where the first cannot be had", () => {
  const models = ["qwen/qwen-image-edit-2511", "unsloth/qwen-image-edit-2511-gguf", "lightricks/ltx-2.3", "unsloth/ltx-2.3-gguf"];
  const on = host("dense-quant", in8Bits(["full", "gguf"], models));
  const offers = downloadOffersFor("unsloth/Qwen-Image-Edit-2511", IMAGE_CATALOG, on);
  const not = (...kinds: DownloadOffer["kind"][]) => bestOffer(offers, (o) => kinds.includes(o.kind))?.kind;
  assert.deepEqual([not(), not("full"), not("full", "gguf")], ["full", "gguf", undefined]);
  assert.deepEqual(told("Lightricks/LTX-2.3", on, VIDEO_CATALOG).map(([title, best, , note]) => [title, best, note]), [
    ["GGUF", true, "Smaller files."],
    ["Full model, 16-bit", false, "The original weights. Needs the most memory."],
  ]);
  const fast = downloadOffersFor("unsloth/Qwen-Image-2.1", IMAGE_CATALOG, RTX);
  assert.equal(bestOffer(fast, (o) => o.kind !== "full"), undefined);
  assert.equal(bestOffer(downloadOffersFor("MiniMaxAI/MiniMax-H3", VIDEO_CATALOG, NO_CARD), () => false), undefined);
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

test("no start card suggests a video model that the load refuses for RAM", () => {
  const entry = {
    model: "nvidia/Cosmos3-Edge",
    scope: "video",
    files: [
      { repoId: "nvidia/Cosmos3-Edge-FP8", downloadBytes: 6e9 },
      { repoId: "nvidia/Cosmos3-Edge", downloadBytes: 9e9 },
    ],
  };
  const choice = (refused: boolean) =>
    chooseStarter(entry as never, { image: IMAGE_CATALOG, video: VIDEO_CATALOG, starters: [], settings: [] } as never, {
      ...host("accelerated", { ...row(["full"], ["nvidia/cosmos3-edge"]), refused }),
      budgetKnown: true,
      isMac: false,
      budget: { gpuGb: 15, systemRamGb: 12.7, denseQuantSchemes: [] },
    })?.id;
  assert.equal(choice(false), "nvidia/Cosmos3-Edge");
  assert.equal(choice(true), undefined);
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

test("our GGUF that no list shows is a build of its model, on its Hub page and on the Create pages", () => {
  const on = host(
    "dense-quant",
    row(["full", "gguf"], ["lightricks/ltx-2", "unsloth/ltx-2-fp8", "unsloth/ltx-2-gguf"]),
    row(["gguf"], ["qwen/qwen-image-edit", "unsloth/qwen-image-edit-gguf"]),
  );
  const builds = (pick: Parameters<typeof offersOfPick>[0], catalog = VIDEO_CATALOG) =>
    offersOfPick(pick, catalog, on)?.offers.map((o) => [o.kind, o.repoId, o.loadKind]);
  const ltx = [["full", "Lightricks/LTX-2", "pipeline"], ["gguf", "unsloth/LTX-2-GGUF", "gguf"]];
  for (const pick of [{ repoId: "Lightricks/LTX-2" }, { repoId: "unsloth/LTX-2-FP8" }, { repoId: "Lightricks/LTX-2", kind: "pipeline" }])
    assert.deepEqual(builds(pick), ltx);
  assert.deepEqual(builds({ repoId: "Qwen/Qwen-Image-Edit" }, IMAGE_CATALOG), [["gguf", "unsloth/Qwen-Image-Edit-GGUF", "gguf"]]);
  const old = host("dense-quant", row(["full"], ["lightricks/ltx-2"]));
  assert.deepEqual(downloadOffersFor("Lightricks/LTX-2", VIDEO_CATALOG, old).map((o) => o.kind), ["full"]);
});

test("a model without a build for this PC stays listed as the host decides", () => {
  const ids = (offers: ReturnType<typeof normalizeMediaOffers>) =>
    catalogToModelOptions(IMAGE_CATALOG, "cpu-only", [], undefined, offers).map((o) => o.id);
  const none = ["hunyuanvideo-community/hunyuanimage-2.1-diffusers", "unsloth/hidream-i1-full"];
  assert.deepEqual(ids(normalizeMediaOffers([row([], none)])), ids(null));
});

test("the Hub page of a model that no list names offers its builds as well", () => {
  const on = host(
    "dense-quant",
    in8Bits(["full", "gguf"], ["black-forest-labs/flux.2-klein-9b", "unsloth/flux.2-klein-9b", "unsloth/flux.2-klein-9b-gguf"]),
    row(["fast_fp8", "full"], ["black-forest-labs/flux.2-dev", "unsloth/flux.2-dev"]),
    row(["gguf", "full"], ["lightricks/ltx-2.3", "unsloth/ltx-2.3-fp8", "unsloth/ltx-2.3-gguf"]),
  );
  const page = (repoId: string, catalog = IMAGE_CATALOG) =>
    offersOfPick({ repoId }, catalog, on)?.offers.map((o) => [o.kind, o.repoId, o.loadKind]);
  for (const id of ["black-forest-labs/FLUX.2-klein-9B", "unsloth/FLUX.2-klein-9B"])
    assert.deepEqual(page(id), [["full", id, "pipeline"], ["gguf", "unsloth/FLUX.2-klein-9B-GGUF", "gguf"]]);
  for (const id of ["black-forest-labs/FLUX.2-dev", "unsloth/FLUX.2-dev"])
    assert.deepEqual(page(id), [["fast_fp8", id, "pipeline"], ["full", id, "pipeline"]]);
  // The repository the files of a listed model are fetched from.
  assert.deepEqual(page("unsloth/LTX-2.3-FP8", VIDEO_CATALOG), page("Lightricks/LTX-2.3", VIDEO_CATALOG));
  // What the server does not offer has no window.
  assert.equal(page("someone/unknown"), undefined);
  // A pick on the Create pages names its file or its kind: nothing changes there.
  assert.equal(offersOfPick({ repoId: "black-forest-labs/FLUX.2-dev", kind: "pipeline" }, IMAGE_CATALOG, on), null);
});

test("the Hub page of FP8 or 4-bit files offers those files, before the other builds of the model", () => {
  const on = host(
    "dense-quant",
    row(["full"], ["ideogram-ai/ideogram-4-fp8", "ideogram-ai/ideogram-4-nf4", "unsloth/ideogram-4-nf4-diffusers", "ideogram-ai/ideogram-4.6-dev"]),
    row(["fast_fp8", "gguf", "full"], [...QWEN, "tongyi-mai/z-image-turbo", "unsloth/z-image-turbo", "unsloth/z-image-turbo-gguf"]),
  );
  const page = (repoId: string, at = on) => {
    const found = offersOfPick({ repoId }, IMAGE_CATALOG, at);
    return found && [found.picked, ...found.offers.map((o) => [o.title, o.repoId])];
  };
  assert.deepEqual(page("ideogram-ai/ideogram-4-fp8"), ["own", ["8-bit files", "ideogram-ai/ideogram-4-fp8"]]);
  for (const id of ["ideogram-ai/ideogram-4-nf4", "unsloth/ideogram-4-nf4-diffusers"]) assert.deepEqual(page(id), ["own", ["4-bit files", id]]);
  for (const [id, title] of [["ideogram-ai/Ideogram-4.6-dev-fp8", "8-bit files"], ["ideogram-ai/Ideogram-4.6-dev-nf4", "4-bit files"]])
    assert.deepEqual(page(id), ["own", [title, id], ["Full model, 16-bit", "ideogram-ai/Ideogram-4.6-dev"]]);
  const bnb = "unsloth/Z-Image-Turbo-unsloth-bnb-4bit";
  assert.deepEqual(page(bnb)?.map((o) => o[0]), ["o", "4-bit files", "Fast FP8", "GGUF", "Full model, 16-bit"]);
  assert.equal(bestOffer(offersOfPick({ repoId: bnb }, IMAGE_CATALOG, on)?.offers ?? [], () => false)?.kind, "fast_fp8");
  // The FP8 files that Fast FP8 fetches are no build of their own, and a PC that runs only the GGUF is offered only that.
  assert.equal(page("unsloth/Qwen-Image-2.1-FP8")?.[0], "fast_fp8");
  const noCard = host("cpu-only", row(["gguf"], ["unsloth/z-image-turbo", "unsloth/z-image-turbo-gguf"]));
  assert.deepEqual(page(bnb, noCard), ["gguf", ["GGUF", "unsloth/Z-Image-Turbo-GGUF"]]);
});

test("a page's own files say what a PC without a graphics card can do with them", () => {
  const on = host(
    "cpu-only",
    row(["full"], ["ideogram-ai/ideogram-4-nf4", "unsloth/ideogram-4-nf4-diffusers", "ideogram-ai/ideogram-4.6-dev"]),
    { ...row(["full"], ["nvidia/cosmos3-nano"]), needs_card: true },
  );
  const own = (repoId: string, catalog = IMAGE_CATALOG) => {
    const offer = offersOfPick({ repoId }, catalog, on)?.offers.find((o) => o.kind === "own");
    return offer && [Boolean(offer.cannotLoad), offer.note];
  };
  const slow = "They run on the processor, which is slow.";
  for (const id of ["ideogram-ai/ideogram-4-nf4", "ideogram-ai/Ideogram-4.6-dev-nf4"])
    assert.deepEqual(own(id), [false, `The files of this page, already in 4 bits. ${slow}`]);
  assert.deepEqual(own("ideogram-ai/Ideogram-4.6-dev-fp8"), [false, `The files of this page, already in 8 bits. ${slow}`]);
  assert.deepEqual(own("unsloth/ideogram-4-nf4-diffusers"), [true, "Needs a graphics card. Studio cannot run these files on this PC."]);
  assert.deepEqual(own("nvidia/Cosmos3-Nano-FP8", VIDEO_CATALOG), [false, "Needs a graphics card. On this PC one clip takes several hours."]);
});
