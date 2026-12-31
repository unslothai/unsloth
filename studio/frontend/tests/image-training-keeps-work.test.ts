// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as datasetFiles from "../src/features/images/train/dataset-files.ts";
import { registerBundlerResolver, readSrc } from "./helpers/kit.ts";
import { effect, handler } from "./helpers/page-code.ts";

registerBundlerResolver();
const { fitDatasetPhotos } = await import("../src/features/images/train/fit-dataset-photos.ts");
const { noteDiffusionTraining, watchDiffusionTraining } = await import(
  "../src/features/training/lib/diffusion-training-activity.ts"
);

const { replacedCaptions, replacedItems } = datasetFiles;
const PANEL = "features/images/train/diffusion-train-panel.tsx";
const settle = () => new Promise<void>((resolve) => setImmediate(resolve));

test("a photo that takes another one's place is named, also when both are as large", () => {
  const files = [new File(["other"], "IMG_1.bmp"), new File(["x"], "IMG_3.jpg"), new File(["a cat"], "IMG_1.txt")];
  assert.deepEqual(replacedItems(files, ["IMG_1.bmp", "IMG_2.jpg"], false), ["IMG_1.bmp"]);
  assert.deepEqual(replacedItems(files, ["img_1.BMP"], false), []);
  assert.deepEqual(replacedItems(files, ["img_1.BMP"], true), ["img_1.BMP"]);
});

const HELD = {
  images: [
    { filename: "a.png", caption: "hand edit", caption_source: "sidecar" },
    { filename: "b.png", caption: "from metadata", caption_source: "metadata" },
    { filename: "c.mp4", caption: null, caption_source: "none" },
  ],
  caption_files: ["a.txt", "metadata.jsonl", "lone.TXT"],
};

test("a caption that would be lost is named, one with the same words is not", async () => {
  const replaced = async (names: string[], text: string, foldCase = false) =>
    (await replacedCaptions(names.map((name) => new File([text], name)), HELD, foldCase)).map((file) => file.name);
  assert.deepEqual(await replaced(["a.txt"], "old export"), ["a.txt"]);
  assert.deepEqual(await replaced(["a.TXT", "new.txt", "c.txt", "a.png"], "old export"), ["a.TXT"]);
  assert.deepEqual(await replaced(["a.txt"], " hand edit\r\n"), []);
  assert.deepEqual(await replaced(["A.txt"], "old export"), []);
  assert.deepEqual(await replaced(["A.txt"], "old export", true), ["A.txt"]);
  assert.deepEqual(await replaced(["b.txt", "b.caption"], "old export"), ["b.txt", "b.caption"]);
  assert.deepEqual(await replaced(["Metadata.jsonl", "lone.txt"], "{}"), ["Metadata.jsonl", "lone.txt"]);
  assert.deepEqual(await replaced(["Captions.jsonl", "other.jsonl"], "{}"), ["Captions.jsonl"]);
});

test("adding a folder again asks about edited captions, and keeping them uploads the rest", async () => {
  const add = async (choice: "replace" | "keep" | null, names: string[], dataset = "photos", text = "old export") => {
    let asked: { names: string[]; captions: string[]; canKeep: boolean } | null = null;
    const sent: unknown[] = [];
    await handler<(name: string, picked: File[]) => Promise<void>>(PANEL, "uploadTo", {
      ...datasetFiles,
      uploadInFlight: { current: false },
      fitDatasetPhotos: async (files: File[]) => ({ files, resized: 0 }),
      loadUploadLimitSettings: async () => ({ maxUploadSizeBytes: 1e6 }),
      refreshInfo: async () => ({ datasets: [{ name: "photos" }], continuation_dataset_names: ["texts"] }),
      listDiffusionDatasetImages: async () => HELD,
      usePlatformStore: { getState: () => ({ deviceType: "linux" }) },
      setReplaceAsk: (ask: (typeof asked & { answer: (choice: unknown) => void }) | null) => {
        if (!ask) return;
        asked = { names: ask.names, captions: ask.captions, canKeep: ask.canKeep };
        ask.answer(choice);
      },
      uploadDiffusionDataset: async (_: string, files: File[], _create: boolean, replaceCaptions: boolean) => {
        sent.push([files.map((file) => file.name), replaceCaptions]);
        return { name: "photos", uploaded: files.length, image_count: 1, caption_count: 1 };
      },
    })(dataset, names.map((name) => new File([text], name)));
    return { asked, sent };
  };
  const folder = ["a.png", "a.txt", "new.png", "new.txt"];
  const asked = { names: ["a.png"], captions: ["a.txt"], canKeep: true };
  assert.deepEqual(await add("keep", folder), { asked, sent: [[["a.png", "new.png", "new.txt"], false]] });
  assert.deepEqual(await add("replace", folder), { asked, sent: [[folder, true]] });
  assert.deepEqual(await add(null, folder), { asked, sent: [] });
  for (const dataset of ["photos", "texts"])
    assert.deepEqual(await add(null, ["a.TXT"], dataset), { asked: { names: [], captions: ["a.TXT"], canKeep: false }, sent: [] });
  assert.deepEqual(await add("keep", ["metadata.jsonl"], "photos", '{"file_name": "c.mp4", "text": "a clip"}'), {
    asked: { names: [], captions: ["metadata.jsonl"], canKeep: true },
    sent: [[["c.txt"], false]],
  });
});

test("keeping captions still captions the new pictures of a metadata.jsonl", async () => {
  const rows = [
    { file_name: "a.png", text: "old export" },
    { file_name: "b.png", text: "old export" },
    { file_name: "c.mp4", text: "a clip" },
    { file_name: "new.png", text: "a new one" },
    { file_name: "own.png", text: "not read" },
    { file_name: "lone.png", text: "not read" },
    { file_name: "absent.png", text: "no picture" },
  ];
  const metadata = new File([`${rows.map((row) => JSON.stringify(row)).join("\r\n")}\nnot json\nnull\n`], "Metadata.jsonl");
  const pictures = ["a.png", "b.png", "new.png", "own.png", "own.txt", "lone.png"].map((name) => new File(["x"], name));
  const kept = await datasetFiles.keepingCaptions([...pictures, metadata], [metadata], HELD, false);
  assert.deepEqual(kept.slice(0, pictures.length), pictures);
  const added = await Promise.all(kept.slice(pictures.length).map(async (file) => [file.name, await file.text()]));
  assert.deepEqual(added, [["c.txt", "a clip"], ["new.txt", "a new one"]]);
  assert.deepEqual(await replacedCaptions(kept, HELD, false), []);

  const captions = new File(['{"file_name": "new.png", "text": "read instead"}'], "captions.jsonl");
  const both = [...pictures, captions, metadata];
  const names = async (left: File[]) =>
    (await datasetFiles.keepingCaptions(both, left, HELD, false)).slice(both.length - left.length).map((file) => file.name);
  assert.deepEqual(await names([metadata]), ["c.txt"]);
  assert.deepEqual(await names([captions]), ["new.txt"]);

  const captionsOnly = { images: [], caption_files: ["metadata.jsonl"], metadata_names: ["new.png"] };
  const first = await datasetFiles.keepingCaptions([...pictures, metadata], [metadata], captionsOnly, false);
  assert.deepEqual(first.slice(pictures.length).map((file) => file.name), ["a.txt", "b.txt", "lone.txt"]);
});

test("a photo over the server's limit goes up smaller, under its own name", async () => {
  const files = [new File(["big"], "big.JPG", { type: "image/jpeg" }), new File(["s"], "small.png"), new File(["a"], "big.txt")];
  const { files: sent, resized } = await fitDatasetPhotos(
    files,
    async (file: File) => (file.name === "big.JPG" ? 6000 : 800),
    async (_: File, side: number) => `data:image/jpeg,${side}`,
  );
  assert.deepEqual(sent.map((f: File) => f.name), ["big.JPG", "small.png", "big.txt"]);
  assert.deepEqual([resized, await sent[0].text(), sent[1] === files[1], sent[2] === files[2]], [1, "4096", true, true]);
});

test("the loaded image model never replaces the training model the person picked", () => {
  for (const picked of [true, false]) {
    let family = "sdxl";
    effect(PANEL, "setFamilyName(loadedFamily)", {
      seededFromLoaded: { current: false },
      modelPickedByUser: { current: picked },
      loadedFamily: "z-image",
      families: [{ name: "z-image" }],
      setFamilyName: (name: string) => (family = name),
    })();
    assert.equal(family, picked ? "sdxl" : "z-image");
  }
  for (const page of ["features/images/images-page.tsx", "features/video/video-page.tsx"])
    assert.match(readSrc(page), /setTrainFamilyName\(family\);\s*setTrainModelPicked\(true\);/);
});

test("a hidden trigger is not sent, and a failed run says why", () => {
  const panel = readSrc(PANEL);
  assert.match(panel, /instance_prompt: fullyCaptioned \? undefined : instancePrompt\.trim\(\) \|\| undefined,/);
  assert.match(panel, /viewRun\.status !== "completed" && viewRun\.message && \(/);
});

test("Desktop knows of an image training run until the run has ended", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const published: boolean[] = [];
  let answer: () => Promise<boolean> = async () => {
    throw new Error("Not signed in yet");
  };
  const stop = watchDiffusionTraining((active: boolean) => published.push(active), () => answer(), 1000);
  const next = async () => {
    await settle();
    t.mock.timers.tick(1000);
    await settle();
  };
  answer = async () => true;
  await next();
  await next();
  assert.deepEqual(published, [false, true]);
  answer = async () => {
    throw new Error("busy");
  };
  await next();
  assert.deepEqual(published, [false, true]);
  answer = async () => false;
  await next();
  assert.deepEqual(published, [false, true, false]);
  noteDiffusionTraining(true);
  assert.equal(published.at(-1), true);
  stop();
  noteDiffusionTraining(false);
  assert.equal(published.at(-1), true);
});
