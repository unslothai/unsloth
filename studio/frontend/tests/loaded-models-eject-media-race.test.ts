// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// #23301: ejecting a stale Loaded Models row must not unload a replacement
// model loaded by another client in the round trip. The eject names the exact
// load the status showed (expected_load_id); a swapped resident answers
// superseded and keeps generating.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

register("./helpers/loaded-models-eject-resolver.mjs", import.meta.url);

const stub = await import("./helpers/loaded-models-eject-stub.ts");
const { ejectLoadedModel } = await import(
  "../src/features/loaded-models/loaded-models-api.ts"
);

function mediaRow(source: "image" | "video", name: string, residentLoadId?: string) {
  return {
    id: `${source}:${name}`,
    kind: source,
    source,
    name,
    detail: "test",
    ...(residentLoadId !== undefined ? { residentLoadId } : {}),
  };
}

test("image eject unloads only the load the status showed", async () => {
  stub.resetMediaStub();
  stub.mediaState.diffusion = { repo_id: "model-a", load_id: "load-a" };
  const outcome = await ejectLoadedModel(mediaRow("image", "model-a"));
  assert.deepEqual(stub.mediaState.diffusionUnloads, ["load-a"]);
  assert.deepEqual(outcome, { status: "ejected" });
  assert.equal(stub.mediaState.diffusion, null);
});

test("image eject leaves a replacement loaded in the round trip alone", async () => {
  stub.resetMediaStub();
  stub.mediaState.diffusion = { repo_id: "model-a", load_id: "load-a" };
  stub.mediaState.swapOnNextStatus = "diffusion";
  const outcome = await ejectLoadedModel(mediaRow("image", "model-a"));
  assert.deepEqual(stub.mediaState.diffusionUnloads, ["load-a"]);
  assert.equal(outcome.status, "replaced");
  assert.equal(stub.mediaState.diffusion?.load_id, "load-b");
});

test("video eject leaves a replacement loaded in the round trip alone", async () => {
  stub.resetMediaStub();
  stub.mediaState.video = { repo_id: "model-a", load_id: "load-a" };
  stub.mediaState.swapOnNextStatus = "video";
  const outcome = await ejectLoadedModel(mediaRow("video", "model-a"));
  assert.deepEqual(stub.mediaState.videoUnloads, ["load-a"]);
  assert.equal(outcome.status, "replaced");
  assert.equal(stub.mediaState.video?.load_id, "load-b");
});

test("a row already replaced at the status read unloads nothing", async () => {
  stub.resetMediaStub();
  stub.mediaState.diffusion = { repo_id: "model-b", load_id: "load-b" };
  const outcome = await ejectLoadedModel(mediaRow("image", "model-a"));
  assert.deepEqual(stub.mediaState.diffusionUnloads, []);
  assert.equal(outcome.status, "replaced");
  assert.equal(stub.mediaState.diffusion?.load_id, "load-b");
});

test("same-repo reload before the status read is not unloaded (#23301)", async () => {
  // The row displayed load-a; the same repo was reloaded (load-b) before eject
  // re-read status. Naming the displayed load must supersede, not unload load-b.
  stub.resetMediaStub();
  stub.mediaState.diffusion = { repo_id: "model-a", load_id: "load-b" };
  const outcome = await ejectLoadedModel(mediaRow("image", "model-a", "load-a"));
  assert.deepEqual(stub.mediaState.diffusionUnloads, ["load-a"]);
  assert.equal(outcome.status, "replaced");
  assert.equal(stub.mediaState.diffusion?.load_id, "load-b");
});
