// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { ownMediaPickMeta, shownTaskTag } = await import(
  "../src/features/hub/lib/own-media-model.ts"
);
const { handMediaPick, takeMediaPick, useMediaPickStore } = await import(
  "../src/lib/media-pick-handoff.ts"
);
const { buildLocalInventoryRows } = await import(
  "../src/features/hub/inventory/view-models.ts"
);

const read = (file: string) =>
  readFileSync(new URL(`../src/${file}`, import.meta.url), "utf8");

test("the task of an own file is what the file says, a Hub card's tag still wins", () => {
  assert.equal(shownTaskTag({ task: "text-to-image" }), "text-to-image");
  assert.equal(shownTaskTag({ task: "text-to-video" }), "text-to-video");
  assert.equal(shownTaskTag({ task: "text-to-speech" }), "text-to-speech");
  assert.equal(shownTaskTag({ task: "image-diffusion-unsupported" }), "image-or-video");
  assert.equal(shownTaskTag({ task: "text-generation" }), undefined);
  assert.equal(shownTaskTag({ task: null }), undefined);
  assert.equal(
    shownTaskTag({ pipelineTag: "image-to-image", task: "text-to-image" }),
    "image-to-image",
  );
});

test("family, size and problem of a local row reach the page", () => {
  const [row] = buildLocalInventoryRows([
    {
      id: "/files/my-mix.safetensors",
      display_name: "my-mix",
      path: "/files/my-mix.safetensors",
      source: "custom",
      size_bytes: 1234,
      model_format: "unknown",
      artifact_kind: "single_file_checkpoint",
      task: "text-to-image",
      media_family: "krea-2",
      problem: "The file is not complete.",
    },
  ]);
  assert.equal(row.mediaFamily, "krea-2");
  assert.equal(row.problem, "The file is not complete.");
  assert.equal(row.bytes, 1234);
});

test("the pick is the one of the page's own model menu", () => {
  assert.deepEqual(ownMediaPickMeta({ isGguf: false }, "text-to-image", {}), {
    source: "local",
    isLora: false,
    isDownloaded: true,
    pipelineTag: "text-to-image",
    audioType: null,
    familyOverrideRequired: false,
  });
  const quant = ownMediaPickMeta({ isGguf: true }, "text-to-image", {
    ggufVariant: "Q4_0",
    ggufFilename: "mix-Q4_0.gguf",
    expectedBytes: 5,
  });
  assert.equal(quant.isGguf, true);
  assert.equal(quant.ggufVariant, "Q4_0");
  assert.equal(quant.ggufFilename, "mix-Q4_0.gguf");
});

test("a pick is taken once, and not after its page failed to open", (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: 1_000 });
  const pick = () => {
    handMediaPick({
      page: "images",
      id: "/files/a.gguf",
      meta: { source: "local", isLora: false },
    });
    return useMediaPickStore.getState().pick!;
  };
  const first = pick();
  assert.equal(takeMediaPick(first), true);
  assert.equal(takeMediaPick(first), false);
  const old = pick();
  const newer = pick();
  assert.equal(takeMediaPick(old), false);
  assert.equal(takeMediaPick(newer), true);
  const late = pick();
  t.mock.timers.tick(60_000);
  assert.equal(takeMediaPick(late), false);
  assert.equal(useMediaPickStore.getState().pick, null);
});

test("Run keeps the path of an own file out of the address", () => {
  const hub = read("features/hub/hub-page.tsx");
  const own = hub.slice(hub.indexOf("if (isOwnFileModel(selectedModel)"));
  const branch = own.slice(0, own.indexOf("return;"));
  assert.match(branch, /handMediaPick\(\{\s*page: mediaPage,\s*id: selectedModel\.loadId,/);
  assert.match(branch, /navigate\(\{ to: `\/\$\{mediaPage\}`, search: \{\} \}\)/);
  assert.ok(
    hub.indexOf("if (isOwnFileModel(selectedModel)") <
      hub.indexOf("diffusionRouteSearch(selection.repoId ?? selectedModel.hubRepoId"),
  );
  for (const [file, page] of [
    ["features/images/images-page.tsx", "images"],
    ["features/video/video-page.tsx", "video"],
    ["features/audio/hooks/use-audio-handoff.ts", "audio"],
  ]) {
    const source = read(file);
    assert.match(source, new RegExp(`useHandedMediaPick\\("${page}"\\)`), file);
    assert.match(source, /if \(!takeMediaPick\(handedPick\)\) return;/, file);
  }
});

test("Run loads the file when Images was left on Only download it", () => {
  const images = read("features/images/images-page.tsx");
  const effect = images.slice(images.indexOf('useHandedMediaPick("images")'));
  const toLoad = effect.search(
    /if \(busy === null && modelSelectionAction === "download"\) \{\s*setModelSelectionAction\("load"\);\s*return;/,
  );
  assert.ok(toLoad > 0 && toLoad < effect.indexOf("takeMediaPick(handedPick)"));
  assert.match(effect, /handleModelSelect, imagePresets\.hydrated, modelSelectionAction\]\);/);
});
