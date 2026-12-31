// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { replacedPhotos } from "../src/features/images/train/dataset-files.ts";
import { registerBundlerResolver, readSrc } from "./helpers/kit.ts";
import { effect } from "./helpers/page-code.ts";

registerBundlerResolver();
const { fitDatasetPhotos } = await import("../src/features/images/train/fit-dataset-photos.ts");
const { noteDiffusionTraining, watchDiffusionTraining } = await import(
  "../src/features/training/lib/diffusion-training-activity.ts"
);

const PANEL = "features/images/train/diffusion-train-panel.tsx";
const settle = () => new Promise<void>((resolve) => setImmediate(resolve));

test("a photo that takes another one's place is named, the same file again is not", () => {
  const held = [{ filename: "IMG_1.jpg", size_bytes: 3 }, { filename: "IMG_2.jpg", size_bytes: 3 }];
  const files = [new File(["other"], "IMG_1.jpg"), new File(["abc"], "IMG_2.jpg"), new File(["x"], "IMG_3.jpg")];
  assert.deepEqual(replacedPhotos(files, held), ["IMG_1.jpg"]);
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
  assert.deepEqual(published, [false, true], "asked again after an unanswered question");
  answer = async () => {
    throw new Error("busy");
  };
  await next();
  assert.deepEqual(published, [false, true]);
  answer = async () => false;
  await next();
  assert.deepEqual(published, [false, true, false]);
  noteDiffusionTraining(true);
  assert.equal(published.at(-1), true, "the Train panel reports a new run at once");
  stop();
  noteDiffusionTraining(false);
  assert.equal(published.at(-1), true);
});
