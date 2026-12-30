// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { handler } from "./helpers/page-code.ts";

class TooLarge extends Error {}
type Item = { id: string; name: string; media: { workflow?: string } };
const picture = (workflow = "txt2img"): Item => ({ id: "image:1", name: "fox", media: { workflow } });

const recipe = { model: "unsloth/FLUX.2-klein-4B", seed: 7, created_at: 1 };
const stamp = async (_src: string, _bytes: Uint8Array, image: unknown) => {
  assert.deepEqual(image, recipe);
  return new Blob(["stamped"], { type: "image/png" });
};

const stampedFile = ({ encode = stamp, embedded = JSON.stringify(recipe) } = {}) =>
  handler<(item: Item, maxBytes?: number) => Promise<File>>("features/images/images-page.tsx", "stampedFile", {
    pngRecipe: () => ({ recipe: embedded }),
    libraryItemFile: async () => new File(["original"], "fox.png", { type: "image/png" }),
    encodeExport: encode,
    LibraryFileTooLarge: TooLarge,
  });

test("a generated picture is stamped from the recipe in its own file", async () => {
  const file = await stampedFile()(picture());
  assert.deepEqual([file.name, file.type, await file.text()], ["fox.png", "image/png", "stamped"]);
});

test("pictures that cannot be stamped are saved as they are", async () => {
  const failing = async () => {
    throw new Error("no canvas");
  };
  for (const options of [{ embedded: "" }, { embedded: "{" }, { encode: failing }])
    assert.equal(await (await stampedFile(options)(picture())).text(), "original");
  const stampedCopy = () => {};
  const readerFor = handler<(item: Item) => unknown>("features/images/images-page.tsx", "stampReader", {
    galleryIdOf: ({ id }: Item) => id.split("image:")[1],
    madeByHand: ({ workflow }: Item["media"]) => workflow === "markup",
    stampedFile: stampedCopy,
  });
  assert.equal(readerFor(picture()), stampedCopy);
  assert.equal(readerFor(picture("markup")), undefined);
  assert.equal(readerFor({ ...picture(), id: "video:1" }), undefined);
});

test("a stamped copy that outgrows the zip is refused like any large file", async () => {
  await assert.rejects(stampedFile()(picture(), 3), TooLarge);
});
