// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  buildExif,
  copyPngTextChunks,
  importedRecipe,
  matchLoraTags,
  importNotApplied,
  parseA1111Parameters,
  parseComfyPrompt,
  pngTextChunks,
  APPLIED_RECIPE_KEYS,
  INFO_RECIPE_KEYS,
  newerRecipeSchema,
  PENDING_RECIPE_KEYS,
  readEmbeddedRecipe,
  recipeSettings,
  unknownRecipeKeys,
  withJpegExif,
  withWebpExif,
} from "../src/features/images/lib/image-metadata.ts";
import { readSrc } from "./helpers/kit.ts";

// 8x8 files written by Pillow: a JFIF JPEG, a simple lossy WebP and a lossless WebP.
const JPEG_B64 =
  "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYnKSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCj/wAARCAAIAAgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwCzRRRXwR9sf//Z";
const WEBP_LOSSY_B64 =
  "UklGRjoAAABXRUJQVlA4IC4AAADQAQCdASoIAAgAAUAmJaACdLoB+AADsAD+pNf/TSPGkeNI+Yt/84ljqd3aAAAA";
const WEBP_LOSSLESS_B64 =
  "UklGRh4AAABXRUJQVlA4TBEAAAAvB8ABAAdQvCIXpf+BiOh/AAA=";

const bytes = (b64: string) => new Uint8Array(Buffer.from(b64, "base64"));

const RECIPE = JSON.stringify({
  prompt: "a sloth hiking, 日本語 ok",
  negative_prompt: "blurry",
  width: 1024,
  height: 768,
  steps: 4,
  guidance: 1,
  seed: 6630007,
  batch_seed: 6630007,
  batch_size: 1,
  model: "unsloth/FLUX.2-klein-4B-GGUF",
  workflow: "txt2img",
  loras: ["sloth-style:0.8"],
});
const PARAMETERS =
  "a sloth hiking, 日本語 ok\nNegative prompt: blurry\nSteps: 4, CFG scale: 1.0, Seed: 6630007, Size: 1024x768, Model: unsloth/FLUX.2-klein-4B-GGUF";

function chunk(type: string, data: number[] = []): number[] {
  const len = data.length;
  return [
    len >>> 24,
    (len >>> 16) & 255,
    (len >>> 8) & 255,
    len & 255,
    ...[...type].map((c) => c.charCodeAt(0)),
    ...data,
    1,
    2,
    3,
    4,
  ];
}
const latin1 = (s: string) => [...s].map((c) => c.charCodeAt(0));
const utf8 = (s: string) => [...new TextEncoder().encode(s)];
function png(...chunks: number[][]): Uint8Array<ArrayBuffer> {
  return new Uint8Array([
    0x89,
    0x50,
    0x4e,
    0x47,
    0x0d,
    0x0a,
    0x1a,
    0x0a,
    ...chunks.flat(),
  ]);
}
function chunkTypes(p: Uint8Array): string[] {
  const types: string[] = [];
  let at = 8;
  while (at < p.length) {
    const len =
      (p[at] << 24) | (p[at + 1] << 16) | (p[at + 2] << 8) | p[at + 3];
    types.push(String.fromCharCode(...p.subarray(at + 4, at + 8)));
    at += 12 + len;
  }
  return types;
}

// Pillow writes tEXt for Latin-1 text and an uncompressed iTXt for anything else.
const galleryPng = () =>
  png(
    chunk("IHDR", [0, 0, 0, 1]),
    chunk("iTXt", [...latin1("unsloth\0\0\0\0\0"), ...utf8(RECIPE)]),
    chunk("iTXt", [...latin1("parameters\0\0\0\0\0"), ...utf8(PARAMETERS)]),
    chunk("IDAT", [9]),
    chunk("IEND"),
  );

test("PNG text chunks read back, tEXt and uncompressed iTXt", () => {
  const p = png(
    chunk("IHDR"),
    chunk("tEXt", latin1("parameters\0a sloth")),
    chunk("IEND"),
  );
  assert.deepEqual(pngTextChunks(p), { parameters: "a sloth" });
  assert.deepEqual(readEmbeddedRecipe(galleryPng()), {
    recipe: RECIPE,
    parameters: PARAMETERS,
  });
});

test("a re-encoded PNG keeps the original's recipe chunks, once", () => {
  const canvasPng = png(
    chunk("IHDR", [0, 0, 0, 2]),
    chunk("IDAT", [7]),
    chunk("IEND"),
  );
  const once = copyPngTextChunks(galleryPng(), canvasPng);
  assert.deepEqual(chunkTypes(once), ["IHDR", "iTXt", "iTXt", "IDAT", "IEND"]);
  assert.deepEqual(readEmbeddedRecipe(once), {
    recipe: RECIPE,
    parameters: PARAMETERS,
  });
  assert.deepEqual(copyPngTextChunks(galleryPng(), once), once);
  assert.equal(
    copyPngTextChunks(new Uint8Array([1, 2, 3]), canvasPng),
    canvasPng,
  );
});

test("JPEG export carries the recipe as EXIF after the JFIF header, idempotently", () => {
  const jpeg = bytes(JPEG_B64);
  const out = withJpegExif(jpeg, { recipe: RECIPE, parameters: PARAMETERS });
  assert.deepEqual(
    [...out.subarray(0, 4)],
    [0xff, 0xd8, 0xff, 0xe0],
    "SOI then APP0",
  );
  const app0End = 4 + ((out[4] << 8) | out[5]);
  assert.deepEqual(
    [...out.subarray(app0End, app0End + 2)],
    [0xff, 0xe1],
    "EXIF right after APP0",
  );
  assert.deepEqual(readEmbeddedRecipe(out), {
    recipe: RECIPE,
    parameters: PARAMETERS,
  });
  assert.ok(
    Buffer.from(out).subarray(-200).equals(Buffer.from(jpeg).subarray(-200)),
  );
  assert.deepEqual(
    withJpegExif(out, { recipe: RECIPE, parameters: PARAMETERS }),
    out,
  );
});

test("a recipe too big for one JPEG segment keeps the parameters text", () => {
  const huge = JSON.stringify({ prompt: "x".repeat(70_000) });
  const out = withJpegExif(bytes(JPEG_B64), {
    recipe: huge,
    parameters: PARAMETERS,
  });
  assert.deepEqual(readEmbeddedRecipe(out), { parameters: PARAMETERS });
});

for (const [name, b64] of [
  ["lossy", WEBP_LOSSY_B64],
  ["lossless", WEBP_LOSSLESS_B64],
] as const) {
  test(`WebP (${name}) export becomes VP8X with an EXIF chunk`, () => {
    const out = withWebpExif(
      bytes(b64),
      { recipe: RECIPE, parameters: PARAMETERS },
      8,
      8,
    );
    const text = Buffer.from(out).toString("latin1");
    assert.equal(text.slice(12, 16), "VP8X");
    assert.equal(out[20] & 0x08, 0x08, "EXIF flag");
    assert.equal(
      new DataView(out.buffer).getUint32(4, true),
      out.length - 8,
      "RIFF size",
    );
    assert.equal(
      (out[24] | (out[25] << 8) | (out[26] << 16)) + 1,
      8,
      "canvas width",
    );
    assert.deepEqual(readEmbeddedRecipe(out), {
      recipe: RECIPE,
      parameters: PARAMETERS,
    });
    assert.deepEqual(
      withWebpExif(out, { recipe: RECIPE, parameters: PARAMETERS }, 8, 8),
      out,
    );
  });
}

test("EXIF is big-endian with UNICODE UserComment, as piexif writes it", () => {
  const tiff = buildExif({ parameters: "hi" });
  assert.ok(tiff);
  assert.deepEqual([...tiff.subarray(0, 4)], [0x4d, 0x4d, 0, 0x2a]);
  const text = Buffer.from(tiff).toString("latin1");
  assert.ok(text.includes("UNICODE\0\0h\0i"));
  assert.equal(buildExif({}), null);
});

test("AUTOMATIC1111 parameters parse into settings", () => {
  const parsed = parseA1111Parameters(
    'masterpiece, a cat\nwearing a hat\nNegative prompt: lowres, bad hands\nSteps: 28, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 6.5, Seed: 1234567890, Size: 832x1216, Model hash: abc, Model: sdxl_base, Lora hashes: "a: 1, b: 2", Version: v1.10.1',
  );
  assert.deepEqual(parsed, {
    prompt: "masterpiece, a cat\nwearing a hat",
    negative_prompt: "lowres, bad hands",
    steps: 28,
    guidance: 6.5,
    seed: 1234567890,
    width: 832,
    height: 1216,
    model: "sdxl_base",
    sampler: "dpmpp_2m",
    schedule_type: "karras",
  });
  assert.equal(
    parseA1111Parameters("just a caption")?.prompt,
    "just a caption",
  );
});

test("Unsloth's recipe wins over the parameters text; neither gives null", () => {
  assert.equal(
    importedRecipe({ recipe: RECIPE, parameters: "other\nSteps: 1" })?.prompt,
    "a sloth hiking, 日本語 ok",
  );
  assert.equal(
    importedRecipe({ recipe: "{not json", parameters: PARAMETERS })?.steps,
    4,
  );
  assert.equal(importedRecipe({}), null);
  assert.equal(importedRecipe({ recipe: "[1,2]" }), null);
});

test("restorable settings are type-checked and fall back to the form's values", () => {
  const defaults = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
  const hostile = recipeSettings(
    {
      prompt: "p",
      width: "9999",
      steps: 2.5,
      guidance: Number.NaN,
      seed: "1",
      loras: [1, "a:1"],
      batch_size: 0,
    },
    defaults,
  );
  assert.equal(hostile.width, 1024);
  assert.equal(hostile.steps, 8);
  assert.equal(hostile.guidance, 3.5);
  assert.equal(hostile.seed, null);
  assert.deepEqual(hostile.loras, ["a:1"]);
  assert.equal(hostile.batch_size, 1);
  const full = recipeSettings(JSON.parse(RECIPE), defaults);
  assert.equal(full.seed, 6630007);
  assert.equal(full.height, 768);
  assert.deepEqual(full.loras, ["sloth-style:0.8"]);
});

test("the Images page wires downloads, the stamp setting and import", () => {
  const page = readSrc("features/images/images-page.tsx");
  for (const format of ["png", "jpeg", "webp"]) assert.ok(page.includes(`saveAs(item, "${format}")`), format);
  assert.match(page, /useLibrarySettingsStore\.getState\(\)\.imageInfoStamp/);
  assert.match(
    page,
    /onImportFromFile=\{\(\) => importFileRef\.current\?\.click\(\)\}/,
  );
  assert.match(page, /onDrop=\{onImportDrop\}/);
  const store = readSrc("features/library/settings-store.ts");
  assert.match(store, /imageInfoStamp: false,/);
});

// ComfyUI's default text-to-image graph from its `prompt` chunk, seed wired through a primitive.
const COMFY_PROMPT = JSON.stringify({
  "3": {
    class_type: "KSampler",
    inputs: {
      seed: ["10", 0],
      steps: 20,
      cfg: 8,
      sampler_name: "euler",
      scheduler: "normal",
      denoise: 1,
      model: ["4", 0],
      positive: ["6", 0],
      negative: ["7", 0],
      latent_image: ["5", 0],
    },
  },
  "4": {
    class_type: "CheckpointLoaderSimple",
    inputs: { ckpt_name: "v1-5-pruned-emaonly.safetensors" },
  },
  "5": {
    class_type: "EmptyLatentImage",
    inputs: { width: 512, height: 768, batch_size: 1 },
  },
  "6": {
    class_type: "CLIPTextEncode",
    inputs: { text: "beautiful scenery nature glass bottle", clip: ["4", 1] },
  },
  "7": {
    class_type: "CLIPTextEncode",
    inputs: { text: "text, watermark", clip: ["4", 1] },
  },
  "8": {
    class_type: "VAEDecode",
    inputs: { samples: ["3", 0], vae: ["4", 2] },
  },
  "9": {
    class_type: "SaveImage",
    inputs: { filename_prefix: "ComfyUI", images: ["8", 0] },
  },
  "10": { class_type: "PrimitiveInt", inputs: { value: 156680208700286 } },
});

test("a ComfyUI PNG imports its prompt, seed, steps, CFG, size and checkpoint", () => {
  const comfyPng = png(
    chunk("IHDR"),
    chunk("tEXt", latin1(`prompt\0${COMFY_PROMPT}`)),
    chunk("tEXt", latin1('workflow\0{"nodes":[]}')),
    chunk("IEND"),
  );
  const embedded = readEmbeddedRecipe(comfyPng);
  assert.equal(embedded.comfyPrompt, COMFY_PROMPT);
  assert.deepEqual(importedRecipe(embedded), {
    prompt: "beautiful scenery nature glass bottle",
    negative_prompt: "text, watermark",
    seed: 156680208700286,
    steps: 20,
    guidance: 8,
    sampler: "euler",
    width: 512,
    height: 768,
    model: "v1-5-pruned-emaonly.safetensors",
  });
  assert.equal(
    parseComfyPrompt('{"1":{"class_type":"SaveImage","inputs":{}}}'),
    null,
  );
  assert.equal(parseComfyPrompt("not json"), null);
  assert.equal(
    importedRecipe({ recipe: RECIPE, comfyPrompt: COMFY_PROMPT })?.steps,
    4,
  );
});

// As ComfyUI's WebP save writes it: IFD0 Model is the prompt, Make the workflow, no Exif IFD.
const COMFY_WEBP_B64 =
  "UklGRvACAABXRUJQVlA4WAoAAAAIAAAABwAABwAAVlA4TBEAAAAvB8ABAAdQniKXov+BiOh/AABFWElGuAIAAE1NAC" +
  "oAAAAIAAIBDwACAAAAFwAAACYBEAACAAACeQAAAD4AAAAAd29ya2Zsb3c6eyJub2RlcyI6IFtdfQAAcHJvbXB0Onsi" +
  "MyI6IHsiY2xhc3NfdHlwZSI6ICJLU2FtcGxlciIsICJpbnB1dHMiOiB7InNlZWQiOiA0MiwgInN0ZXBzIjogMjUsIC" +
  "JjZmciOiA3LjAsICJzYW1wbGVyX25hbWUiOiAiZXVsZXJfYW5jZXN0cmFsIiwgInNjaGVkdWxlciI6ICJrYXJyYXMi" +
  "LCAiZGVub2lzZSI6IDEuMCwgIm1vZGVsIjogWyI0IiwgMF0sICJwb3NpdGl2ZSI6IFsiNiIsIDBdLCAibmVnYXRpdm" +
  "UiOiBbIjciLCAwXSwgImxhdGVudF9pbWFnZSI6IFsiNSIsIDBdfX0sICI0IjogeyJjbGFzc190eXBlIjogIkNoZWNr" +
  "cG9pbnRMb2FkZXJTaW1wbGUiLCAiaW5wdXRzIjogeyJja3B0X25hbWUiOiAic2RfeGxfYmFzZV8xLjAuc2FmZXRlbn" +
  "NvcnMifX0sICI1IjogeyJjbGFzc190eXBlIjogIkVtcHR5TGF0ZW50SW1hZ2UiLCAiaW5wdXRzIjogeyJ3aWR0aCI6" +
  "IDEwMjQsICJoZWlnaHQiOiAxMDI0LCAiYmF0Y2hfc2l6ZSI6IDF9fSwgIjYiOiB7ImNsYXNzX3R5cGUiOiAiQ0xJUF" +
  "RleHRFbmNvZGUiLCAiaW5wdXRzIjogeyJ0ZXh0IjogImEgcmVkIGZveCIsICJjbGlwIjogWyI0IiwgMV19fSwgIjci" +
  "OiB7ImNsYXNzX3R5cGUiOiAiQ0xJUFRleHRFbmNvZGUiLCAiaW5wdXRzIjogeyJ0ZXh0IjogImJsdXJyeSIsICJjbG" +
  "lwIjogWyI0IiwgMV19fX0AAA==";

test("a ComfyUI WebP imports its graph from EXIF Model, with sampler and schedule", () => {
  const embedded = readEmbeddedRecipe(bytes(COMFY_WEBP_B64));
  assert.ok(embedded.comfyPrompt?.startsWith("{"));
  assert.deepEqual(importedRecipe(embedded), {
    prompt: "a red fox",
    negative_prompt: "blurry",
    seed: 42,
    steps: 25,
    guidance: 7,
    sampler: "euler_a",
    schedule_type: "karras",
    width: 1024,
    height: 1024,
    model: "sd_xl_base_1.0.safetensors",
  });
});

const COMFY_FLUX_PROMPT = JSON.stringify({
  "13": {
    class_type: "SamplerCustomAdvanced",
    inputs: {
      noise: ["25", 0],
      guider: ["22", 0],
      sampler: ["16", 0],
      sigmas: ["17", 0],
      latent_image: ["27", 0],
    },
  },
  "25": { class_type: "RandomNoise", inputs: { noise_seed: 219670278747233 } },
  "22": {
    class_type: "BasicGuider",
    inputs: { model: ["30", 0], conditioning: ["26", 0] },
  },
  "26": {
    class_type: "FluxGuidance",
    inputs: { guidance: 3.5, conditioning: ["6", 0] },
  },
  "6": {
    class_type: "CLIPTextEncode",
    inputs: { text: "a fennec fox", clip: ["11", 0] },
  },
  "12": {
    class_type: "UNETLoader",
    inputs: { unet_name: "flux1-dev.safetensors", weight_dtype: "default" },
  },
  "30": {
    class_type: "ModelSamplingFlux",
    inputs: {
      max_shift: 1.15,
      base_shift: 0.5,
      width: 1024,
      height: 1024,
      model: ["12", 0],
    },
  },
  "16": { class_type: "KSamplerSelect", inputs: { sampler_name: "euler" } },
  "17": {
    class_type: "BasicScheduler",
    inputs: { scheduler: "simple", steps: 20, denoise: 1, model: ["30", 0] },
  },
  "27": {
    class_type: "EmptySD3LatentImage",
    inputs: { width: 1024, height: 768, batch_size: 1 },
  },
});

test("a ComfyUI Flux graph imports through SamplerCustomAdvanced and FluxGuidance", () => {
  assert.deepEqual(parseComfyPrompt(COMFY_FLUX_PROMPT), {
    prompt: "a fennec fox",
    seed: 219670278747233,
    steps: 20,
    guidance: 3.5,
    sampler: "euler",
    width: 1024,
    height: 768,
    model: "flux1-dev.safetensors",
  });
  // Flux checkpoint example: KSampler at cfg 1, the real guidance on FluxGuidance.
  const ksampler = JSON.parse(COMFY_PROMPT);
  ksampler["3"].inputs.positive = ["26", 0];
  ksampler["3"].inputs.cfg = 1;
  ksampler["26"] = {
    class_type: "FluxGuidance",
    inputs: { guidance: 3.5, conditioning: ["6", 0] },
  };
  const flux = parseComfyPrompt(JSON.stringify(ksampler));
  assert.equal(flux?.prompt, "beautiful scenery nature glass bottle");
  assert.equal(flux?.guidance, 3.5);
});

// A little-endian EXIF block holding one UserComment, as a non-piexif writer lays it out.
function littleEndianExifJpeg(comment: Uint8Array): Uint8Array<ArrayBuffer> {
  const tiff = new Uint8Array(8 + 18 + 18 + comment.length);
  const v = new DataView(tiff.buffer);
  tiff.set([0x49, 0x49, 0x2a, 0]);
  v.setUint32(4, 8, true);
  v.setUint16(8, 1, true);
  v.setUint16(10, 0x8769, true);
  v.setUint16(12, 4, true);
  v.setUint32(14, 1, true);
  v.setUint32(18, 26, true);
  v.setUint16(26, 1, true);
  v.setUint16(28, 0x9286, true);
  v.setUint16(30, 7, true);
  v.setUint32(32, comment.length, true);
  v.setUint32(36, 44, true);
  tiff.set(comment, 44);
  const length = 2 + 6 + tiff.length;
  return new Uint8Array([
    0xff,
    0xd8,
    0xff,
    0xe1,
    length >> 8,
    length & 0xff,
    0x45,
    0x78,
    0x69,
    0x66,
    0,
    0,
    ...tiff,
    0xff,
    0xd9,
  ]);
}

function utf16(text: string, bigEndian: boolean): Uint8Array {
  const out = new Uint8Array(8 + text.length * 2);
  out.set(latin1("UNICODE\0"));
  const v = new DataView(out.buffer);
  for (let i = 0; i < text.length; i++)
    v.setUint16(8 + i * 2, text.charCodeAt(i), !bigEndian);
  return out;
}

test("a UNICODE UserComment decodes in either byte order inside a little-endian EXIF", () => {
  for (const bigEndian of [true, false]) {
    const read = readEmbeddedRecipe(
      littleEndianExifJpeg(utf16(PARAMETERS, bigEndian)),
    );
    assert.equal(
      read.parameters,
      PARAMETERS,
      bigEndian ? "piexif-style UTF-16BE" : "byte-order UTF-16LE",
    );
  }
});

test("a connected model's settings survive a round through the file", () => {
  const recipe = {
    prompt: "p",
    workflow: "edit",
    model_kind: "connection",
    provider_id: "p1",
    connection_options: { quality: "high" },
    edit_match_source: true,
    snapback: true,
    sources: { init: { key: "a" } },
  };
  const settings = recipeSettings(recipe, { width: 1024, height: 1024, steps: 8, guidance: 3.5 });
  const { sources: _dropped, ...kept } = recipe;
  assert.partialDeepStrictEqual(settings, kept);
  assert.deepEqual(unknownRecipeKeys(recipe), []);
});

test("an imported reference count is capped at the request limit", () => {
  const defaults = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
  const capped = recipeSettings(
    { prompt: "p", workflow: "reference", reference_image_count: 1e9 },
    defaults,
  );
  assert.equal(capped.reference_image_count, 15);
  assert.equal(
    recipeSettings({ prompt: "p", reference_image_count: 3 }, defaults)
      .reference_image_count,
    3,
  );
});

test("the ComfyUI model is the loader feeding the sampler, through a LoRA loader", () => {
  const graph = JSON.parse(COMFY_PROMPT);
  // An unused checkpoint listed first, and the sampler fed by a LoRA on another UNet.
  const reordered = {
    "1": {
      class_type: "CheckpointLoaderSimple",
      inputs: { ckpt_name: "unused.safetensors" },
    },
    ...graph,
    "11": {
      class_type: "UNETLoader",
      inputs: { unet_name: "flux1-dev.safetensors" },
    },
    "12": {
      class_type: "LoraLoaderModelOnly",
      inputs: { model: ["11", 0], lora_name: "x.safetensors" },
    },
  };
  reordered["3"] = {
    ...graph["3"],
    inputs: { ...graph["3"].inputs, model: ["12", 0] },
  };
  assert.equal(
    parseComfyPrompt(JSON.stringify(reordered))?.model,
    "flux1-dev.safetensors",
  );
});

function withLoras(loaders: Record<string, unknown>[], from: unknown = ["4", 0]) {
  const graph = JSON.parse(COMFY_PROMPT);
  let model = from;
  loaders.forEach((loader, i) => {
    const { class_type = "LoraLoaderModelOnly", ...inputs } = loader;
    graph[`2${i}`] = { class_type, inputs: { model, ...inputs } };
    model = [`2${i}`, 0];
  });
  graph["3"].inputs.model = model;
  return graph;
}
const INK = { lora_name: "ink.safetensors", strength_model: 0.65 };
const WASH = { class_type: "LoraLoader", lora_name: "styles\\wash.safetensors", strength_model: 1.2, strength_clip: 1 };
const importLoras = (graph: unknown, family: string | null = "flux.2-klein") => {
  const r = importedRecipe({ comfyPrompt: JSON.stringify(graph) }, family)!;
  return { model: r.model, tags: r.lora_tags, notes: importNotApplied(r, family) };
};
const localLoras = (...ids: string[]) => ids.map((id) => ({ id, display_name: id, source: "local" }));

test("a workflow's LoRAs are set with their strength, in the order they were applied", () => {
  const graph = withLoras([INK, WASH]);
  graph["40"] = { class_type: "LoraLoaderModelOnly", inputs: { model: ["4", 0], lora_name: "unused.safetensors", strength_model: 1 } };
  const { tags, notes } = importLoras(graph);
  assert.deepEqual(notes, []);
  assert.deepEqual(matchLoraTags(tags, localLoras("wash", "unused", "ink")), {
    loras: ["ink:0.65", "wash:1.2"],
    unmatched: [],
    notes: [],
  });
  assert.deepEqual(matchLoraTags(tags, localLoras("wash")).unmatched, ["ink.safetensors"]);
  graph["41"] = { class_type: "PrimitiveFloat", inputs: { value: 0.4 } };
  graph["20"].inputs.strength_model = ["41", 0];
  graph["21"].inputs.strength_model = 0;
  assert.deepEqual(importLoras(graph).tags, [{ name: "ink.safetensors", weight: 0.4 }]);
});

test("a workflow's LoRAs are found behind a guider and behind a switch", () => {
  const graph = JSON.parse(COMFY_FLUX_PROMPT);
  graph["31"] = { class_type: "LoraLoaderModelOnly", inputs: { model: ["12", 0], ...INK } };
  graph["32"] = { class_type: "ComfySwitchNode", inputs: { switch: ["33", 0], on_false: ["12", 0], on_true: ["31", 0] } };
  graph["33"] = { class_type: "PrimitiveBoolean", inputs: { value: true } };
  graph["30"].inputs.model = ["32", 0];
  assert.deepEqual(importLoras(graph), {
    model: "flux1-dev.safetensors",
    tags: [{ name: "ink.safetensors", weight: 0.65 }],
    notes: [],
  });
  graph["33"].inputs.value = false;
  assert.deepEqual(importLoras(graph), { model: "flux1-dev.safetensors", tags: undefined, notes: [] });
});

test("a workflow's LoRA that is not set is named", () => {
  const graph = withLoras([INK, WASH]);
  for (const family of ["sdxl", "flux.1"])
    assert.deepEqual(importLoras(graph, family), {
      model: "v1-5-pruned-emaonly.safetensors",
      tags: undefined,
      notes: [
        "LoRA ink.safetensors (strength 0.65, add it by hand)",
        "LoRA styles\\wash.safetensors (strength 1.2, add it by hand)",
      ],
    });
  assert.deepEqual(importLoras(withLoras([INK]), null).notes, [
    "LoRA ink.safetensors (strength 0.65, load its model first)",
  ]);
  const odd = importLoras(withLoras([INK, { ...WASH, strength_model: -1 }, { ...INK, lora_name: "far.safetensors", strength_model: ["99", 0] }]));
  assert.deepEqual(odd.tags, [{ name: "ink.safetensors", weight: 0.65 }]);
  assert.deepEqual(odd.notes, ["LoRA far.safetensors (add it by hand)", "LoRA styles\\wash.safetensors (add it by hand)"]);
});

test("LoRAs in a loader of an add-on are named, those switched off are not", () => {
  const several = {
    class_type: "Power Lora Loader (rgthree)",
    lora_1: { on: true, lora: "wash.safetensors", strength: 0.8 },
    lora_2: { on: false, lora: "off.safetensors", strength: 1 },
  };
  const both = importLoras(withLoras([INK, several]));
  assert.deepEqual(both.tags, [{ name: "ink.safetensors", weight: 0.65 }]);
  assert.deepEqual(both.notes, ["LoRA wash.safetensors (add it by hand)"]);
  const stack = withLoras([{ class_type: "CR Apply LoRA Stack", lora_stack: ["50", 0] }]);
  stack["50"] = {
    class_type: "CR LoRA Stack",
    inputs: { switch_1: "On", lora_name_1: "a.safetensors", switch_2: "Off", lora_name_2: "b.safetensors", lora_name_3: "None", lora_stack: ["51", 0] },
  };
  stack["51"] = { class_type: "LoRA Stacker", inputs: { lora_count: 1, lora_name_1: "c.safetensors", lora_name_2: "d.safetensors" } };
  assert.deepEqual(importLoras(stack).notes, ["LoRA a.safetensors (add it by hand)", "LoRA c.safetensors (add it by hand)"]);
  const words = importLoras(withLoras([{ class_type: "Lora Loader (LoraManager)", text: "<lora:ink:0.5>" }]));
  assert.deepEqual(words.notes, ["LoRA ink (add it by hand)"]);
});

test("a second sampler's other LoRAs, and all of them when the way to the model is lost, are named", () => {
  const graph = withLoras([INK]);
  graph["60"] = { class_type: "KSampler", inputs: { ...graph["3"].inputs } };
  assert.deepEqual(importLoras(graph).notes, []);
  graph["61"] = { class_type: "LoraLoaderModelOnly", inputs: { model: ["20", 0], lora_name: "detail.safetensors", strength_model: 1 } };
  graph["60"].inputs.model = ["61", 0];
  assert.deepEqual(importLoras(graph).tags, [{ name: "ink.safetensors", weight: 0.65 }]);
  assert.deepEqual(importLoras(graph).notes, ["LoRA detail.safetensors (add it by hand)"]);
  graph["61"].inputs = { model: ["4", 0], ...INK, strength_model: 1.2 };
  assert.deepEqual(importLoras(graph).tags, [{ name: "ink.safetensors", weight: 0.65 }]);
  assert.deepEqual(importLoras(graph).notes, ["LoRA ink.safetensors (strength 1.2 for another sampler left out)"]);
  const merged = withLoras([INK, WASH]);
  merged["21"] = { class_type: "ModelMergeSimple", inputs: { model1: ["4", 0], model2: ["20", 0], ratio: 0.5 } };
  assert.deepEqual(importLoras(merged), {
    model: undefined,
    tags: undefined,
    notes: ["LoRA ink.safetensors (add it by hand)"],
  });
  const loop = withLoras([INK, WASH]);
  loop["20"].inputs.model = ["21", 0];
  assert.equal(importLoras(loop).model, undefined);
});

test("a LoRA named twice is set once and the second weight is named", () => {
  assert.deepEqual(matchLoraTags([{ name: "ink", weight: 0.5 }, { name: "b/ink", weight: 0.3 }], localLoras("ink")), {
    loras: ["ink:0.5"],
    unmatched: [],
    notes: ["LoRA b/ink (named twice, weight 0.3 left out)"],
  });
});

test("a file drop on the preview is always claimed before the image filter", () => {
  const page = readSrc("features/images/images-page.tsx");
  const start = page.indexOf("const onImportDrop");
  const drop = page.slice(
    start,
    page.indexOf("[importSettingsFromFile],", start),
  );
  assert.ok(
    drop.indexOf("event.preventDefault()") <
      drop.indexOf('f.type.startsWith("image/")'),
  );
  assert.match(drop, /toast\.error\(/);
  // Desktop: Tauri hands drops over as paths, so the preview is a native drop target too.
  assert.match(page, /ref=\{previewDropRef\}/);
  assert.match(
    page,
    /useNativeDropTarget\(\{ onDrop: \(paths\) => void importNativePath\(paths\[0\]\) \}\)/,
  );
});

test("imported steps, CFG and strength land inside the request bounds; A1111 strength is read", () => {
  const defaults = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
  const parsed = parseA1111Parameters(
    "a cat\nSteps: 150, CFG scale: 30, Seed: 5, Size: 512x512, Denoising strength: 0.45",
  );
  assert.equal(parsed?.strength, 0.45);
  const settings = recipeSettings(parsed ?? { prompt: "" }, defaults);
  assert.equal(settings.steps, 100);
  assert.equal(settings.guidance, 20);
  assert.equal(settings.strength, 0.45);
  assert.equal(
    recipeSettings({ prompt: "p", strength: 3 }, defaults).strength,
    1,
  );
});

test("sampler and schedule come back from the recipe and from A1111 labels", () => {
  const defaults = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
  const fromRecipe = recipeSettings(
    { prompt: "p", sampler: "euler_a", schedule_type: "karras" },
    defaults,
  );
  assert.equal(fromRecipe.sampler, "euler_a");
  assert.equal(fromRecipe.schedule_type, "karras");
  assert.equal(recipeSettings({ prompt: "p", sampler: 3 }, defaults).sampler, undefined);
  const parsed = parseA1111Parameters(
    "a cat\nSteps: 20, Sampler: Euler a, Schedule type: Exponential, CFG scale: 7, Seed: 1",
  );
  assert.equal(parsed?.sampler, "euler_a");
  assert.equal(parsed?.schedule_type, "exponential");
  // Unknown labels stay as written so the import can say it did not apply them.
  assert.equal(
    parseA1111Parameters("a cat\nSteps: 20, Sampler: UniPC")?.sampler,
    "UniPC",
  );
});

test("an older recipe without the newer fields still loads with the form's values", () => {
  const defaults = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
  // A recipe from before batch_seed, sampler, generator and schema_version existed.
  const old = { prompt: "old", width: 512, height: 512, steps: 4, guidance: 0, seed: 7, created_at: 1 };
  const settings = recipeSettings(old, defaults);
  assert.equal(settings.seed, 7);
  assert.equal(settings.batch_seed, null);
  assert.equal(settings.sampler, undefined);
  assert.equal(settings.batch_size, 1);
  assert.deepEqual(unknownRecipeKeys(old), []);
  assert.equal(newerRecipeSchema(old), false);
  assert.equal(importedRecipe({ recipe: JSON.stringify(old) })?.prompt, "old");
});

test("a newer recipe loads what this build knows and names what it does not", () => {
  const defaults = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
  const future = {
    ...JSON.parse(RECIPE),
    schema_version: 2,
    cfg_rescale: 0.7,
    freeu_b1: 1.1,
    tiling: false,
    empty_list: [],
    unset: null,
  };
  const recipe = importedRecipe({ recipe: JSON.stringify(future) });
  assert.ok(recipe);
  const settings = recipeSettings(recipe, defaults);
  assert.equal(settings.seed, 6630007);
  assert.deepEqual(unknownRecipeKeys(recipe), ["freeu_b1", "tiling"]);
  assert.equal(settings.cfg_rescale, 0.7);
  // Without the control on the loaded model it is named by label, not by key; with it, it restores.
  assert.deepEqual(importNotApplied(recipe), ["CFG rescale 0.7"]);
  assert.deepEqual(
    importNotApplied(recipe, "sdxl", false, { cfg_rescale: { min: 0, max: 1, default: 0 } }),
    [],
  );
  assert.equal(newerRecipeSchema(recipe), true);
  // Every key today's recipe writes is known, so a current image reports nothing.
  assert.deepEqual(unknownRecipeKeys(JSON.parse(RECIPE)), []);
  assert.deepEqual(unknownRecipeKeys({ prompt: "p", generation_seconds: 1.25, generation_count: 2 }), []);
  assert.deepEqual(unknownRecipeKeys({ prompt: "p", coalesced_batch_size: 3, coalesced_index: 1 }), []);
  assert.equal(
    new Set([...APPLIED_RECIPE_KEYS, ...INFO_RECIPE_KEYS, ...PENDING_RECIPE_KEYS]).size,
    APPLIED_RECIPE_KEYS.length + INFO_RECIPE_KEYS.length + PENDING_RECIPE_KEYS.length,
  );
});

test("an unmapped ComfyUI sampler is kept by name; prototype names map to nothing", () => {
  const graph = (sampler_name: string, scheduler: string) =>
    JSON.stringify({
      "1": { class_type: "CLIPTextEncode", inputs: { text: "a fox" } },
      "2": {
        class_type: "KSampler",
        inputs: { positive: ["1", 0], seed: 3, steps: 9, cfg: 4, sampler_name, scheduler },
      },
    });
  assert.equal(parseComfyPrompt(graph("uni_pc", "normal"))?.sampler, "uni_pc");
  assert.equal(parseComfyPrompt(graph("uni_pc", "normal"))?.schedule_type, undefined);
  const hostile = parseComfyPrompt(graph("constructor", "toString"));
  assert.equal(hostile?.sampler, "constructor");
  assert.equal(hostile?.schedule_type, undefined);
});

test("the import names a sampler or schedule the loaded model does not offer", () => {
  const page = readSrc("features/images/images-page.tsx");
  const start = page.indexOf(
    "const notApplied = [\n        ...importNotApplied(\n          recipe,\n          status?.loaded ? status.family : null,",
  );
  assert.ok(start > 0);
  const block = page.slice(start, page.indexOf("[restoreSettings,", start));
  assert.match(block, /notApplied\.unshift\(`sampler \$\{labelOf\(SAMPLER_LABELS, settings\.sampler\)\}`\)/);
  assert.match(block, /notApplied\.unshift\(`schedule \$\{labelOf\(SCHEDULE_LABELS, settings\.schedule_type\)\}`\)/);
  assert.match(page, /Object\.hasOwn\(labels, id\)/);
  assert.match(block, /offered\.schedule_types\.includes\(settings\.schedule_type\)/);
  assert.match(block, /newerRecipeSchema\(recipe\)/);
  // A loaded model with no sampler choice still names a recorded sampler.
  assert.match(block, /status\?\.loaded && samplerOptions\.length === 0/);
});

test("imported numbers land inside the generation request's bounds", () => {
  const defaults = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
  const s = recipeSettings(
    {
      prompt: "p",
      seed: -5,
      batch_seed: -1,
      batch_size: 500,
      strength: 0,
      upscale: 9,
      reference_resolution: 100000,
    },
    defaults,
  );
  assert.equal(s.seed, null);
  assert.equal(s.batch_seed, null);
  assert.equal(s.batch_size, 32);
  assert.equal(s.strength, undefined);
  assert.equal(s.upscale, 4);
  assert.equal(s.reference_resolution, 2048);
  const low = recipeSettings({ prompt: "p", upscale: 0.5, reference_resolution: 8, strength: 0.3 }, defaults);
  assert.equal(low.upscale, 1);
  assert.equal(low.reference_resolution, 256);
  assert.equal(low.strength, 0.3);
});

test("UNICODE UserComment byte order is read from the whole text, not its first character", () => {
  const text = "一只猫, sitting on a mat\nSteps: 7, CFG scale: 4, Seed: 99, Size: 8x8";
  // UTF-16LE inside a big-endian TIFF (first character U+4E00 looks big-endian on its own).
  const le = bytes("/9j/4AAQSkZJRgABAQAAAQABAAD/4QC+RXhpZgAATU0AKgAAAAgAAYdpAAQAAAABAAAAGgAAAAAAAZKGAAEAAACKAAAALAAAAABVTklDT0RFAABO6lMrcywAIABzAGkAdAB0AGkAbgBnACAAbwBuACAAYQAgAG0AYQB0AAoAUwB0AGUAcABzADoAIAA3ACwAIABDAEYARwAgAHMAYwBhAGwAZQA6ACAANAAsACAAUwBlAGUAZAA6ACAAOQA5ACwAIABTAGkAegBlADoAIAA4AHgAOAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAIAAgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDwGiiimI//2Q==");
  assert.equal(readEmbeddedRecipe(le).parameters, text);
  assert.equal(importedRecipe(readEmbeddedRecipe(le))?.seed, 99);
  // Our own big-endian writer with the same first character.
  const be = withJpegExif(bytes(JPEG_B64), { parameters: text });
  assert.equal(readEmbeddedRecipe(be).parameters, text);
});

test("ComfyUI's SDXL, SD3 and Flux text encoders import their prompt", () => {
  const graph = (encoder: Record<string, unknown>) =>
    JSON.stringify({
      "1": encoder,
      "2": { class_type: "CLIPTextEncodeSDXL", inputs: { text_g: "lowres", text_l: "lowres" } },
      "3": {
        class_type: "KSampler",
        inputs: { positive: ["1", 0], negative: ["2", 0], seed: 5, steps: 20, cfg: 6, sampler_name: "euler", scheduler: "normal" },
      },
    });
  const sdxl = parseComfyPrompt(
    graph({ class_type: "CLIPTextEncodeSDXL", inputs: { text_g: "a castle on a hill", text_l: "castle", width: 1024 } }),
  );
  assert.equal(sdxl?.prompt, "a castle on a hill");
  assert.equal(sdxl?.negative_prompt, "lowres");
  const sd3 = parseComfyPrompt(
    graph({ class_type: "CLIPTextEncodeSD3", inputs: { clip_l: "c", clip_g: "c", t5xxl: "a detailed castle" } }),
  );
  assert.equal(sd3?.prompt, "a detailed castle");
  const flux = parseComfyPrompt(
    graph({ class_type: "CLIPTextEncodeFlux", inputs: { clip_l: "castle", t5xxl: "a castle at dawn", guidance: 4 } }),
  );
  assert.equal(flux?.prompt, "a castle at dawn");
  assert.equal(flux?.guidance, 4);
});

test("pre-1.9 AUTOMATIC1111 sampler names carry their schedule; denoising strength means img2img", () => {
  const legacy = parseA1111Parameters("a cat\nSteps: 20, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 1, Size: 512x512");
  assert.equal(legacy?.sampler, "dpmpp_2m");
  assert.equal(legacy?.schedule_type, "karras");
  // An explicit Schedule type wins over the suffix.
  const both = parseA1111Parameters("a cat\nSteps: 20, Sampler: Euler a, Schedule type: Uniform, CFG scale: 7");
  assert.equal(both?.sampler, "euler_a");
  assert.equal(both?.schedule_type, "uniform");
  assert.equal(parseA1111Parameters("a cat\nSteps: 20, Sampler: UniPC Karras")?.sampler, "UniPC");
  const img2img = parseA1111Parameters("a cat\nSteps: 20, CFG scale: 7, Seed: 1, Denoising strength: 0.4");
  assert.equal(img2img?.workflow, "img2img");
  assert.equal(img2img?.strength, 0.4);
  // txt2img hires fix: the strength belongs to the hires pass, so it is not restored.
  const hires = parseA1111Parameters(
    "a cat\nSteps: 20, CFG scale: 7, Seed: 1, Denoising strength: 0.7, Hires upscale: 2, Hires upscaler: Latent",
  );
  assert.equal(hires?.workflow, undefined);
  assert.equal(hires?.strength, undefined);
});

test("ComfyUI denoise below 1 imports as img2img at that strength", () => {
  const graph = (denoise: number) =>
    JSON.stringify({
      "1": { class_type: "CLIPTextEncode", inputs: { text: "a fox" } },
      "2": { class_type: "KSampler", inputs: { positive: ["1", 0], seed: 3, steps: 9, cfg: 4, denoise } },
    });
  assert.equal(parseComfyPrompt(graph(0.6))?.strength, 0.6);
  assert.equal(parseComfyPrompt(graph(0.6))?.workflow, "img2img");
  assert.equal(parseComfyPrompt(graph(1))?.workflow, undefined);
  assert.equal(parseComfyPrompt(graph(1))?.strength, undefined);
  const sca = JSON.stringify({
    "1": { class_type: "CLIPTextEncode", inputs: { text: "a fox" } },
    "2": { class_type: "BasicGuider", inputs: { conditioning: ["1", 0] } },
    "3": { class_type: "BasicScheduler", inputs: { steps: 20, scheduler: "simple", denoise: 0.5 } },
    "4": { class_type: "SamplerCustomAdvanced", inputs: { guider: ["2", 0], sigmas: ["3", 0] } },
  });
  assert.equal(parseComfyPrompt(sca)?.strength, 0.5);
  assert.equal(parseComfyPrompt(sca)?.workflow, "img2img");
});

test("the import warns when the loaded model runs at another precision than the recipe", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /"transformer_quant", "text_encoder_quant", "transformer_cache", "attention_backend"\] as const\)\.filter/);
  assert.match(page, /\(recipe\[key\] \?\? null\) !== \(status\[key\] \?\? null\)/);
});

test("imported LoRAs stay within the request's count, id and weight bounds", () => {
  const defaults = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
  const many = Array.from({ length: 12 }, (_, i) => `lora${i}:1`);
  assert.equal(recipeSettings({ prompt: "p", loras: many }, defaults).loras.length, 8);
  assert.deepEqual(
    recipeSettings(
      { prompt: "p", loras: ["a:5", "b:-1", "org/c:d:0.5", `${"x".repeat(513)}:1`, ":1", "noweight", "e:NaN"] },
      defaults,
    ).loras,
    ["a:2", "b:0", "org/c:d:0.5"],
  );
});

test("imported LoRA ids are trimmed and deduplicated like the request does", () => {
  const defaults = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
  assert.deepEqual(
    recipeSettings({ prompt: "p", loras: ["a:1", " a :0.5", "b:1", "b:2"] }, defaults).loras,
    ["a:1", "b:1"],
  );
});

test("the import names LoRAs and a negative prompt the loaded model cannot apply", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /status\.supports_lora === false && settings\.loras\.length > 0/);
  assert.match(page, /status\?\.supports_negative_prompt === false && settings\.negative_prompt && settings\.guidance > 0/);
});

test("the import compares the whole build and names baked LoRAs; ComfyUI's GPU SDE sampler stays distinct", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /\(\["gguf_filename", "transformer_quant", "text_encoder_quant", "transformer_cache", "attention_backend"\] as const\)\.filter/);
  assert.match(page, /notApplied\.unshift\(`baked LoRAs \$\{baked\.join\(", "\)\} \(load-time\)`\)/);
  const graph = JSON.stringify({
    "1": { class_type: "CLIPTextEncode", inputs: { text: "a fox" } },
    "2": { class_type: "KSampler", inputs: { positive: ["1", 0], seed: 3, steps: 9, cfg: 4, sampler_name: "dpmpp_2m_sde_gpu" } },
  });
  assert.equal(parseComfyPrompt(graph)?.sampler, "dpmpp_2m_sde_gpu");
});

test("a Connection recipe keeps its marker; a ControlNet recipe is named as not applied", () => {
  const defaults = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
  assert.equal(recipeSettings({ prompt: "p", model_kind: "connection" }, defaults).model_kind, "connection");
  assert.equal(recipeSettings({ prompt: "p", model_kind: "gguf" }, defaults).model_kind, undefined);
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /settings\.seed === null && !isCloudRun\(settings\)/);
  assert.match(page, /notApplied\.unshift\(`ControlNet \$\{recipe\.controlnet\}`\)/);
});

test("Extend takes its own sides and amount, never an invalid or unrelated setting", () => {
  const defaults = { width: 1024, height: 1024, steps: 9, guidance: 0 };
  const choice = { percent: 45, top: true, bottom: false, left: false, right: true };
  const read = (extend_canvas: unknown, workflow = "outpaint") =>
    recipeSettings({ prompt: "p", workflow, extend_canvas }, defaults).extend_canvas;
  assert.deepEqual(read(choice), choice);
  assert.equal(read(choice, "inpaint"), undefined);
  for (const invalid of [null, {}, { ...choice, percent: 51 }, { ...choice, left: "false" },
    { ...choice, top: false, right: false }]) {
    assert.equal(read(invalid), undefined);
  }
});
