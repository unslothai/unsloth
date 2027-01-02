// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  imageCheckpointSelection,
  checkpointFirst,
  assetLabel,
  isRequiredAssetJob,
  additionalAssetDownloads,
  selectDownloadEntries,
  downloadBytes,
  formatDownloadBytes,
} from "../src/features/hub/download-manager/required-assets.ts";
test("training and checkpoint downloads keep their labels alongside staged assets", () => {
  assert.equal(isRequiredAssetJob({ variant: `@training-${"a".repeat(32)}` }), false);
  assert.equal(isRequiredAssetJob({ variant: "@stage", checkpoint: true }), false);
  assert.equal(isRequiredAssetJob({ variant: "@stage", checkpoint: false }), true);
  assert.equal(isRequiredAssetJob({ variant: "@legacy", scopedFiles: ["main.gguf"] }), false);
  assert.equal(isRequiredAssetJob({ variant: "@legacy", scopedFiles: ["vae/model.safetensors"] }), true);
});

const model = {
  repoId: "m",
  files: ["model.gguf"],
  checkpoint: true,
  bytes: 6.3e9,
};
const assets = {
  repoId: "a",
  files: ["encoder.bin"],
  checkpoint: false,
  bytes: 10.8e9,
};
test("model-only preserves checkpoints and excludes explicitly identified assets", () => {
  assert.deepEqual(selectDownloadEntries([model, assets], false), [model]);
  assert.deepEqual(selectDownloadEntries([model, assets], true), [
    model,
    assets,
  ]);
  assert.equal(formatDownloadBytes(downloadBytes([model, assets])), "17.1 GB");
});
test("unknown-size assets still need disclosure; an absent marker is not an asset", () => {
  const unsized = { ...assets, bytes: 0 };
  assert.deepEqual(
    additionalAssetDownloads([model, unsized, { repoId: "legacy", bytes: 2 }]),
    [unsized],
  );
  assert.equal(formatDownloadBytes(0), "Size unknown");
});
test("cache-aware plans with only checkpoints do not request an asset download", () => {
  assert.deepEqual(additionalAssetDownloads([model]), []);
  assert.deepEqual(additionalAssetDownloads([]), []);
});

test("encoder configuration does not mislabel a decoder asset group", () => {
  assert.equal(
    assetLabel({
      repoId: "unsloth/Qwen-Image-2.1",
      bytes: 1.4e9,
      files: [
        "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json",
        "vae/diffusion_pytorch_model.safetensors",
        "processor/tokenizer.json",
      ],
    }),
    "Decoder & configuration",
  );
  assert.equal(
    assetLabel({
      repoId: "unsloth/Qwen-Image-2.1-FP8",
      bytes: 9.4e9,
      files: ["Qwen-Image-2.1-text_encoder-FP8.safetensors"],
    }),
    "Text encoder (FP8)",
  );
});

test("the encoder file determines precision, never the repository or a config file", () => {
  const repoId = "unsloth/Qwen-Image-2.1-FP8";
  const label = (...files: string[]) => assetLabel({ repoId, files, bytes: 100 });
  const int8 = "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors";
  assert.equal(label(int8, "text_encoder-FP8.json"), "Text encoder (INT8)");
  assert.equal(label("text_encoder/model.safetensors"), "Text encoder");
  assert.equal(label(int8, "text_encoder-FP8.safetensors"), "Text encoder");
  assert.equal(label(int8, "vae/model.safetensors"), "Encoder & decoder");
  assert.equal(label("FLUX.1-text_encoder_2-INT8-ConvRot.safetensors"), "Text encoder (INT8)");
  assert.equal(label(int8, "clip.safetensors"), "Text encoder");
  assert.equal(
    assetLabel({ repoId, files: [int8, "Qwen-Image-2.1-INT8.safetensors"], bytes: 20e9 }, "Required files"),
    "Required files",
  );
});

test("encoder-first plans download the checkpoint first without mutating the plan", () => {
  const decoder = { ...assets, repoId: "decoder" };
  const original = [assets, model, decoder];
  assert.deepEqual(checkpointFirst(original), [model, assets, decoder]);
  assert.deepEqual(original, [assets, model, decoder]);
  assert.deepEqual(checkpointFirst([assets, decoder]), [assets, decoder]);
});

test("the download manager names companion files, falling back to required assets", () => {
  assert.equal(
    assetLabel(
      {
        repoId: "Qwen/Qwen-Image-2.1",
        bytes: 0,
        files: [
          "text_encoder/model-00001-of-00004.safetensors",
          "vae/diffusion_pytorch_model.safetensors",
        ],
      },
      "Required assets",
    ),
    "Encoder & decoder",
  );
  assert.equal(
    assetLabel(
      {
        repoId: "Qwen/Qwen-Image-2.1",
        bytes: 0,
        files: ["scheduler/config.json"],
      },
      "Required assets",
    ),
    "Required assets",
  );
  assert.equal(
    assetLabel({ repoId: "Qwen/Qwen-Image-2.1", bytes: 0 }, "Required assets"),
    "Required assets",
  );
  // Without a fallback the dialog keeps naming the repo.
  assert.equal(
    assetLabel({ repoId: "Qwen/Qwen-Image-2.1", bytes: 0 }),
    "Qwen-Image-2.1",
  );
});

test("reopening an SDXL card follows its queued or adopted checkpoint through completion", () => {
  const repo = "owner/animagine";
  const standard = { filename: "animagine.safetensors", bytes: 123 };
  const opt = { filename: "animagine-opt.safetensors", bytes: 124 };
  const files = [opt, standard];
  const select = (picked?: string, queued?: string, scoped?: string[]) =>
    imageCheckpointSelection(repo, files, picked, queued, scoped);
  assert.equal(select().selected, standard);
  const reopened = select(undefined, opt.filename);
  assert.equal(reopened.active, opt);
  assert.equal(reopened.selected, opt);
  assert.equal(select(reopened.active?.filename).selected, opt);
  assert.equal(select(standard.filename, undefined, [opt.filename]).selected, opt);
  assert.equal(select(undefined, standard.filename, [opt.filename]).selected, opt);
  assert.equal(select(undefined, undefined, ["tokenizer/config.json"]).active, undefined);
});

test("the first checkpoint offered is not an experimental 1-step file", () => {
  const files = ["1step_x0", "2step", "4step", "8step"].map((steps) => ({ filename: `sdxl_lightning_${steps}.safetensors`, bytes: 1 }));
  const select = (some: typeof files, picked?: string) =>
    imageCheckpointSelection("ByteDance/SDXL-Lightning", some, picked, undefined, undefined).selected;
  assert.equal(select(files), files[1]);
  assert.equal(select(files, files[0].filename), files[0]);
  assert.equal(select(files.slice(0, 1)), files[0]);
});

test("a packed repository first suggests the file whose name is closest to its own", () => {
  const split = (...names: string[]) => names.map((name) => `split_files/diffusion_models/${name}.safetensors`);
  const distill = "non_official/diffusion_models/qwen_image_distill_full_bf16.safetensors";
  for (const [name, filenames, first] of [
    ["Qwen-Image", [distill, ...split("qwen_image_2512_bf16", "qwen_image_bf16", "qwen_image_nvfp4")], 1],
    ["Qwen-Image-Edit", split("firered_image_edit_1.0_bf16", "qwen_image_edit_2509_bf16", "qwen_image_edit_bf16"), 1],
    ["Z-Image-Turbo", split("z_image_turbo_bf16", "z_image_turbo_int8_convrot", "z_image_turbo_nvfp4"), 0],
    ["Z-Image", split("z_image_bf16", "z_image_int8_convrot"), 0],
    ["Anima", split("anima-aesthetic-v1.0", "anima-base-v1.0", "anima-turbo-v1.2b"), 0],
    ["LTX2.3", ["diffusion_models/experimental/ltx-2.3-22b-distilled_mxfp8.safetensors", ...split("ltx-2.3-22b-dev_bf16")], 1],
    ["Other", [distill, ...split("first", "second")], 1],
  ] as const) {
    const files = filenames.map((filename) => ({ filename, bytes: 1 }));
    assert.equal(imageCheckpointSelection(`org/${name}`, files, undefined, undefined, undefined).selected, files[first]);
    assert.deepEqual(files.map((file) => file.filename), filenames);
  }
});
