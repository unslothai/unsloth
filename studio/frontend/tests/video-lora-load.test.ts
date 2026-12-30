// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  videoLoraRefusal,
  bakedVideoLoraLabels,
  bakedVideoLoraSpecs,
  heldVideoLoraSpecs,
  MAX_VIDEO_LORAS,
  trainedLoraId,
  videoLoraCapable,
  videoLoraMayStay,
  videoLoraReloadNeeded,
  videoLoraSpecs,
  videoLoraStrengthOnly,
} from "../src/features/video/video-lora.ts";
import type { VideoStatus } from "../src/features/video/api.ts";

import { readSrc } from "./helpers/kit.ts";

function status(over: Partial<VideoStatus>): VideoStatus {
  return {
    loaded: true,
    repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    family: "wan2.2-ti2v-5b",
    base_repo: null,
    device: "cuda",
    dtype: "bfloat16",
    model_kind: "pipeline",
    vae_tiling: false,
    speed_optims: [],
    has_audio: false,
    supports_cfg: true,
    ...over,
  };
}

test("a LoRA repo named without a file shows the file Studio took from it", () => {
  const loaded = status({
    baked_loras: ["Pika-H3-Flex", "style"],
    baked_lora_specs: [{ id: "off", weight: 0 }, { id: "Pika-Labs/Pika-H3-Flex", weight: 1 }, { id: "style", weight: 1 }],
    baked_lora_files: { "Pika-Labs/Pika-H3-Flex": "fl2va/adapter.safetensors" },
  });
  assert.deepEqual(bakedVideoLoraLabels(loaded), ["Pika-H3-Flex (fl2va/adapter.safetensors)", "style"]);
  assert.deepEqual(bakedVideoLoraLabels(status({ baked_loras: ["style"] })), ["style"]);
  assert.deepEqual(bakedVideoLoraLabels(null), []);
});

test("a plain selection sends no loras; ids are trimmed, zero weights and repeats dropped", () => {
  assert.equal(videoLoraSpecs([]), undefined);
  assert.equal(videoLoraSpecs(undefined), undefined);
  assert.equal(videoLoraSpecs([{ id: "  ", weight: 1 }, { id: "a", weight: 0 }]), undefined);
  assert.deepEqual(
    videoLoraSpecs([
      { id: " tarot ", weight: 1 },
      { id: "tarot", weight: 0.5 },
      { id: "style", weight: 0.7 },
    ]),
    [
      { id: "tarot", weight: 1 },
      { id: "style", weight: 0.7 },
    ],
  );
  const many = Array.from({ length: 12 }, (_, i) => ({ id: `l${i}`, weight: 1 }));
  assert.equal(videoLoraSpecs(many)?.length, MAX_VIDEO_LORAS);
});

test("the picker needs a reload exactly when it differs from what the resident build baked", () => {
  const baked = status({ baked_loras: ["tarot"], baked_lora_specs: [{ id: "tarot", weight: 1 }] });
  assert.deepEqual(bakedVideoLoraSpecs(baked), [{ id: "tarot", weight: 1 }]);
  assert.equal(videoLoraReloadNeeded([{ id: "tarot", weight: 1 }], baked), false);
  assert.equal(videoLoraReloadNeeded([{ id: " tarot", weight: 1 }], baked), false);
  assert.equal(videoLoraReloadNeeded([{ id: "tarot", weight: 0.8 }], baked), true);
  assert.equal(videoLoraReloadNeeded([], baked), true);
  const plain = status({});
  assert.equal(videoLoraReloadNeeded([{ id: "tarot", weight: 0 }], plain), false);
  assert.equal(videoLoraReloadNeeded([{ id: "tarot", weight: 1 }], plain), true);
  // Order-free: the merge is a sum.
  const two = status({
    baked_lora_specs: [
      { id: "a", weight: 1 },
      { id: "b", weight: 0.5 },
    ],
  });
  assert.equal(
    videoLoraReloadNeeded(
      [
        { id: "b", weight: 0.5 },
        { id: "a", weight: 1 },
      ],
      two,
    ),
    false,
  );
  assert.equal(videoLoraReloadNeeded([{ id: "a", weight: 1 }], status({ loaded: false })), false);
  assert.equal(videoLoraReloadNeeded([{ id: "a", weight: 1 }], null), false);
});

test("only another strength of an unmerged LoRA is applied without a reload", () => {
  const held = [
    { id: "a", weight: 1 },
    { id: "b", weight: 0.5 },
  ];
  const side = status({ baked_lora_specs: held, lora_strength_in_place: true });
  const pick = (a: number, b = 0.5) => [
    { id: "a", weight: a },
    { id: "b", weight: b },
  ];
  assert.equal(videoLoraStrengthOnly(pick(0.7), side), true);
  assert.equal(videoLoraStrengthOnly(held, side), false);
  // 0 compares with and without and stays in the picker; another set is another build.
  assert.equal(videoLoraStrengthOnly(pick(0), side), true);
  assert.equal(videoLoraStrengthOnly(pick(0, 0), side), true);
  const off = status({ baked_lora_specs: pick(0, 0), lora_strength_in_place: true });
  assert.deepEqual(heldVideoLoraSpecs(off), pick(0, 0));
  assert.deepEqual(bakedVideoLoraSpecs(off), []);
  assert.equal(videoLoraReloadNeeded(pick(0, 0), off), false);
  assert.equal(videoLoraReloadNeeded([{ id: "a", weight: 0 }], off), true);
  assert.equal(videoLoraReloadNeeded([], off), true);
  assert.equal(videoLoraStrengthOnly([], off), false);
  assert.equal(videoLoraStrengthOnly(held, off), true);
  assert.equal(videoLoraStrengthOnly([{ id: "a", weight: 0.7 }], side), false);
  // A build that names them switchable drops and takes back its LoRAs without a reload, in their order.
  const both = { lora_strength_in_place: true, switchable_loras: ["a", "b"] };
  const on = status({ baked_lora_specs: held, ...both });
  for (const some of [[], held.slice(0, 1), held.slice(1), [{ id: "b", weight: 0.2 }]]) {
    assert.equal(videoLoraReloadNeeded(some, on), true);
    assert.equal(videoLoraStrengthOnly(some, on), true);
  }
  const out = status({ baked_lora_specs: [], ...both });
  assert.equal(videoLoraReloadNeeded([], out), false);
  assert.equal(videoLoraStrengthOnly(held, out), true);
  assert.equal(videoLoraStrengthOnly([...held].reverse(), out), false);
  assert.equal(videoLoraStrengthOnly([...held, { id: "c", weight: 1 }], out), false);
  // One at 0 is not computed there, so taking it out changes nothing.
  assert.equal(videoLoraReloadNeeded([], status({ baked_lora_specs: pick(0, 0), ...both })), false);
  // A GGUF keeps its LoRAs beside the weights too, but only a load changes them.
  const gguf = status({ model_kind: "gguf", baked_lora_specs: held, lora_fuse: "side_branch" });
  assert.equal(videoLoraReloadNeeded(pick(0.7), gguf), true);
  assert.equal(videoLoraStrengthOnly(pick(0.7), gguf), false);
});

test("only a full pipeline load offers LoRAs; an older backend reads as none baked", () => {
  assert.equal(videoLoraCapable(status({})), true);
  // An older backend always sends a LoRA refusal reason for GGUF.
  assert.equal(videoLoraCapable(status({ model_kind: "gguf" })), true);
  assert.equal(videoLoraCapable(status({ model_kind: "gguf", lora_refusal: "baked at load" })), false);
  assert.equal(videoLoraCapable(status({ model_kind: "single_file" })), false);
  assert.equal(videoLoraCapable(status({ loaded: false })), false);
  assert.equal(videoLoraCapable(status({ lora_refusal: "LoRAs are not supported for the two-expert Wan2.2 A14B yet" })), false);
  assert.equal(videoLoraCapable(status({ lora_refusal: null })), true);
  assert.deepEqual(bakedVideoLoraSpecs(status({})), []);
  assert.deepEqual(bakedVideoLoraSpecs(status({ loaded: false, baked_lora_specs: [{ id: "a", weight: 1 }] })), []);
});

test("another LoRA on a model that can keep it is applied, not reloaded", () => {
  const held = status({
    baked_loras: ["a"],
    baked_lora_specs: [{ id: "a", weight: 1 }],
    lora_change_in_place: true,
  });
  assert.equal(videoLoraMayStay([{ id: "b", weight: 1 }], held), true);
  assert.equal(videoLoraMayStay([{ id: "a", weight: 1 }, { id: "b", weight: 0.5 }], held), true);
  assert.equal(videoLoraMayStay([{ id: "a", weight: 1 }], held), false);
  assert.equal(videoLoraMayStay([], held), false);
  assert.equal(videoLoraMayStay([{ id: "b", weight: 1 }], { ...held, lora_change_in_place: false }), false);
  const page = readSrc("features/video/video-page.tsx");
  assert.match(page, /mayStay=\{videoLoraMayStay\(loraSelection, status\)\}/);
});

test("a trained adapter deploys under its catalog stem", () => {
  assert.equal(trainedLoraId("/home/u/.unsloth/studio/loras/diffusion/ltx2_tarot.safetensors"), "ltx2_tarot");
  assert.equal(trainedLoraId("C:\\studio\\loras\\diffusion\\wan_clip.SAFETENSORS"), "wan_clip");
  assert.equal(trainedLoraId("plain"), "plain");
});

test("the video load and Reapply carry the selection; single-file loads never do", () => {
  const api = readSrc("features/video/api.ts");
  assert.match(api, /export interface VideoLoadRequest \{[\s\S]*?\n  loras\?: LoraSpecInput\[\];\n\}/);
  assert.match(api, /baked_loras\?: string\[\];\n  baked_lora_specs\?: LoraSpecInput\[\];/);

  const page = readSrc("features/video/video-page.tsx");
  assert.match(page, /type VideoLoadOptions = \{[\s\S]*?loras\?: LoraSpecInput\[\];\n\};/);
  const load = page.slice(page.indexOf("const startRequest = loadVideoModel({"));
  assert.match(
    load.slice(0, 1500),
    /\.\.\.\(videoLoraKind\(opts\.kind\) && videoLoraSpecs\(opts\.loras, true\) \? \{ loras: videoLoraSpecs\(opts\.loras, true\) \} : \{\}\),/,
  );
  // The download plan needs the LoRAs, so it never stages a hosted quantized denoiser.
  const plan = page.slice(page.indexOf("const plan = await getVideoDownloadPlan({\n          model_path: opts.displayRepoId ?? repoId,"));
  assert.match(
    plan.slice(0, 1400),
    /\.\.\.\(videoLoraKind\(opts\.kind\) && videoLoraSpecs\(opts\.loras, true\) \? \{ loras: videoLoraSpecs\(opts\.loras, true\) \} : \{\}\),\n        \}\);/,
  );
  const reapply = page.slice(page.indexOf("const handleReapply = useCallback("));
  assert.match(
    reapply.slice(0, 1200),
    /videoLoraKind\(l\.kind\)\s*\? videoLoraSpecs\(loraSelection, videoLoraStrengthOnly\(loraSelection, status\)\)\s*: undefined,[\s\S]*?\}, \[abandonPick, loadOrStage, loraSelection, pickGuard, pickToast, status\]\);/,
  );
});

test("the load panel shows the picker on pipeline loads, the baked set, and Reload to apply", () => {
  const page = readSrc("features/video/video-page.tsx");
  assert.match(
    page,
    /\{!hosted && loraCapable && \(\s*<VideoLoraField\s+catalog=\{loraCapable \? loraCatalog : EMPTY_LORA_CATALOG\}[\s\S]*?baked=\{bakedVideoLoraLabels\(status\)\}\s*mayStay=\{videoLoraMayStay\(loraSelection, status\)\}\s*reloadNeeded=\{loraReloadNeeded\}[\s\S]*?onReload=\{handleReapply\}/,
  );
  assert.match(page, /listDiffusionLoras\(loraFamily \?\? undefined, loraTask\)/);
  const field = readSrc("features/video/video-lora-field.tsx");
  assert.match(field, /Reload to apply/);
  assert.match(field, /Baked into the loaded model: \{baked\.join\(", "\)\}/);
  assert.match(field, /<LoraAddMenu/);
});

test("video-family adapters get Deploy to Video; image families keep Deploy to Create", () => {
  const src = readSrc("features/images/train/diffusion-train-panel.tsx");
  assert.match(src, /\?\.is_video === true/);
  assert.match(src, /!isVideoFamily\(famName\) \|\| Boolean\(onDeployVideo\)/);
  assert.match(src, /isVideoFamily\(famName\) \? "Deploy to Video" : "Deploy to Create"/);
  assert.match(
    src,
    /viewRun\.catalog_path && canDeployFamily\(viewRun\.family \|\| ""\) && \(\s*<Button[\s\S]{0,200}onClick=\{\(\) => deployRun\(viewRun\)\}/,
  );
  assert.match(
    src,
    /liveDeploy\?\.catalog_path && canDeployFamily\(liveDeploy\.family \|\| ""\) && \(\s*<Button type="button" size="sm" onClick=\{\(\) => deployRun\(liveDeploy\)\}>/,
  );
  assert.match(src, /\(isVideoFamily\(request\.family\) \? onDeployVideo : onDeploy\)\?\.\(request\)/);
});

test("Deploy loads the family base on Video with the adapter at weight 1", () => {
  const page = readSrc("features/video/video-page.tsx");
  assert.match(page, /onDeployVideo=\{handleDeployVideoAdapter\}/);
  const deploy = page.slice(page.indexOf("const handleDeployVideoAdapter = useCallback("));
  const body = deploy.slice(0, 2400);
  assert.match(body, /const loraId = trainedLoraId\(args\.catalogPath\);/);
  assert.match(body, /setPageMode\("create"\);/);
  assert.match(body, /const deployLoras: LoraSpecInput\[\] = \[\{ id: loraId, weight: 1 \}\];/);
  assert.match(body, /const opts: VideoLoadOptions = \{ kind: "pipeline", loras: deployLoras \};/);
  assert.match(body, /void loadOrStage\(args\.baseRepo, opts, "hub", token\)/);
  assert.match(
    page,
    /if \(!active \|\| !deployRequest\) return;\s*const request = useVideoDeployStore\.getState\(\)\.takeDeploy\(\);\s*if \(request\) handleDeployVideoAdapter\(request\);/,
  );
  const images = readSrc("features/images/images-page.tsx");
  assert.match(
    images,
    /onDeployVideo=\{\(args\) => \{\s*useVideoDeployStore\.getState\(\)\.requestDeploy\(args\);\s*void navigateSelf\(\{ to: "\/video" \}\);\s*\}\}/,
  );
  assert.match(images, /onDeploy=\{handleDeployAdapter\}/);
});

test("the reason a LoRA was refused reaches the page, and a plan without an answer does not stop the load", () => {
  const loras = [{ id: "someone/style", weight: 0.8 }];
  const why = "This LoRA was trained for a different model";
  const answer = (message: string, status: number) => Object.assign(new Error(message), { status });
  assert.equal(videoLoraRefusal(answer(why, 400), loras), why);
  assert.equal(videoLoraRefusal(answer(why, 400), []), null);
  assert.equal(videoLoraRefusal(answer("busy", 503), loras), null);
  assert.equal(videoLoraRefusal(new TypeError("Failed to fetch"), loras), null);
});
