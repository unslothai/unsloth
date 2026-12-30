// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { handler } from "./helpers/page-code.ts";

class TooLarge extends Error {}
type Item = { id: string; name: string; media: { workflow?: string } };
const picture = (workflow = "txt2img"): Item => ({ id: "image:1", name: "fox", media: { workflow } });

const stampedFile = ({ encode = async () => new Blob(["stamped"], { type: "image/png" }), known = true } = {}) =>
  handler<(item: Item, maxBytes?: number) => Promise<File>>("features/images/images-page.tsx", "stampedFile", {
    galleryIdOf: ({ id }: Item) => id.split("image:")[1],
    madeByHand: ({ workflow }: Item["media"]) => workflow === "markup",
    imageRecord: async () => {
      if (!known) throw new Error("gone");
      return {};
    },
    libraryItemFile: async () => new File(["original"], "fox.png", { type: "image/png" }),
    encodeExport: encode,
    LibraryFileTooLarge: TooLarge,
  });

test("a generated picture is stamped under its own name", async () => {
  const file = await stampedFile()(picture());
  assert.deepEqual([file.name, file.type, await file.text()], ["fox.png", "image/png", "stamped"]);
});

test("pictures that cannot be stamped are saved as they are", async () => {
  const failing = async () => {
    throw new Error("no canvas");
  };
  for (const [options, item] of [
    [{}, picture("markup")],
    [{}, { ...picture(), id: "upload:1" }],
    [{ known: false }, picture()],
    [{ encode: failing }, picture()],
  ] as const)
    assert.equal(await (await stampedFile(options)(item)).text(), "original");
});

test("a stamped copy that outgrows the zip is refused like any large file", async () => {
  await assert.rejects(stampedFile()(picture(), 3), TooLarge);
});
