// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";
import * as conditioning from "../src/features/images/edit-conditioning.ts";
import * as edit from "../src/features/images/edit-bar/edit-geometry.ts";
import * as sizes from "../src/features/images/image-size.ts";
import * as connected from "../src/features/images/lib/connected-models.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Rgb = readonly number[];
const picture = (width: number, height: number, at: (x: number, y: number) => Rgb) =>
  Uint8ClampedArray.from(
    Array.from({ length: width * height }, (_, i) => [...at(i % width, Math.floor(i / width)), 255]).flat(),
  );
const pixel = (data: Uint8ClampedArray, at: number) => [...data.slice(at * 4, at * 4 + 4)];

test("a crop stays inside the picture, and a grown canvas holds all of it", () => {
  for (const { ratio } of edit.SHAPES) {
    const crop = edit.cropBox(1200, 800, ratio, { x: 9, y: -9 });
    assert.ok(edit.hasShape(crop.width, crop.height, ratio) && crop.top === 0 && crop.left + crop.width === 1200);
    const grown = edit.grownBox(1200, 800, ratio);
    assert.ok(edit.hasShape(grown.width, grown.height, ratio) && grown.width >= 1200 && grown.height >= 800);
  }
});

test("each backdrop colour is cut without a tint, and a missing backdrop is reported", () => {
  for (const key of edit.KEY_COLORS) {
    const drawn = key.rgb.map((value) => (value ? 200 : 20));
    const subject = [150, 140, 145];
    const data = picture(30, 1, (x) => (x < 10 ? drawn : x > 10 ? subject : drawn.map((v, i) => (v + subject[i]) / 2)));
    assert.ok(edit.cutKey(data, 30, 1, key));
    assert.equal(pixel(data, 0)[3], 0);
    assert.deepEqual(pixel(data, 20), [...subject, 255]);
    const [r, g, b, alpha] = pixel(data, 10);
    assert.ok(alpha > 60 && alpha < 200 && key.strength(r, g, b) <= 1);
    assert.notEqual(edit.keyColorFor(picture(9, 9, () => key.rgb)), key);
  }
  assert.equal(edit.cutKey(picture(20, 20, (x) => [120, 100 + x, 90]), 20, 20, edit.KEY_COLORS[0]), false);
});

test("a flat background is cut without a model, but not the same colour inside the subject", () => {
  const data = picture(20, 20, (x, y) => (x < 5 || x > 14 || y < 5 || y > 14 || (x === 9 && y === 9) ? [255, 255, 255] : [20, 60, 120]));
  assert.ok(edit.cutFlat(data, 20, 20));
  assert.deepEqual([pixel(data, 0)[3], pixel(data, 9 * 20 + 9)[3]], [0, 255]);
  assert.equal(edit.cutFlat(picture(40, 40, (x, y) => [x * 6, y * 6, 90]), 40, 40), false);
});

test("an erase changes only what was painted, in the picture's own colours", () => {
  const alpha = (from: number, to: number) => picture(40, 1, () => [0, 0, 0]).map((v, i) => (i % 4 === 3 && (i >> 2 < from || i >> 2 >= to) ? 0 : v));
  const original = picture(40, 1, (x) => (x >= 16 && x < 24 ? [10, 10, 10] : [100, 120, 200]));
  const own = original.slice();
  assert.ok(edit.patchIn(own, picture(40, 1, () => [112, 132, 212]), alpha(15, 25), alpha(8, 32)));
  assert.deepEqual(own, picture(40, 1, () => [100, 120, 200]));
  assert.equal(edit.patchIn(original, picture(40, 1, (x) => (x % 2 ? [255, 255, 255] : [0, 0, 0])), alpha(15, 25), alpha(8, 32)), false);
});

test("marks reach the model as notes, plain words untouched", () => {
  const at = { x: 0.5, y: 0.5 };
  assert.equal(edit.describePrompt(" make it night ", { drawn: false, pins: [] }), "make it night");
  assert.match(edit.describePrompt("add a hat", { drawn: true, pins: [] }), /^add a hat\n[^]*hand-drawn marks/);
  const pins = [{ id: 1, at, text: "red" }, { id: 2, at, text: "blue" }];
  assert.match(edit.describePrompt("", { drawn: false, pins }), /^At pin 1: red\nAt pin 2: blue\n/);
});

type Model = { kind: string; id: string };
const { editModels, editRequest } = loadWithStubs<{
  editModels: (status: object | null, downloaded: object[], connected: object[]) => Model[];
  editRequest: (model: Model, ask: object) => Record<string, unknown>;
}>(new URL("../src/features/images/edit-bar/edit-models.ts", import.meta.url), {
  react: {},
  "../api": {},
  "../connected-models-api": {},
  "../edit-conditioning": conditioning,
  "../image-size": sizes,
  "../lib/connected-models": connected,
  "./edit-download": {},
});
const status = { loaded: true, repo_id: "u/klein", gguf_filename: "q4.gguf", family: "flux.3-klein", workflows: ["txt2img", "edit"] };
const onDisk = { name: "u/klein", model_path: "u/klein", gguf_filename: "q4.gguf", loaded: true };
const hosted = { provider_id: "p1", provider_name: "OpenAI", id: "gpt-image", label: "GPT Image", max_inputs: 16, choices: [] };

test("only models that can edit are offered, and a pick survives its load", () => {
  assert.deepEqual(editModels(status, [onDisk], [hosted]).map((model) => model.kind), ["loaded", "connected"]);
  assert.equal(editModels(null, [onDisk], [])[0].id, editModels(status, [onDisk], [])[0].id);
  assert.deepEqual(editModels({ ...status, workflows: ["txt2img"] }, [], [{ ...hosted, remote: { workflows: ["txt2img"] } }]), []);
});

test("an edit goes to the picked model at the picture's size, saved under the user's words", () => {
  const ask = { prompt: "add a hat\n\nnotes", title: "add a hat", image: "data:", width: 768, height: 512 };
  const send = (model: Model) => {
    const { workflow, width, height, saved_prompt, provider_id, steps } = editRequest(model, ask);
    return [workflow, width, height, saved_prompt, provider_id, steps];
  };
  assert.deepEqual(send(editModels(status, [], [])[0]), ["edit", 768, 512, "add a hat", undefined, undefined]);
  assert.equal(send(editModels({ ...status, workflows: ["reference"] }, [], [])[0])[0], "reference");
  const remote = { workflows: ["edit"], defaults: { steps: 4, guidance: 1 }, conditioning: {} };
  assert.deepEqual(send(editModels(null, [], [{ ...hosted, remote }])[0]).slice(3), ["add a hat", "p1", 4]);
});

test("every edit reaches a model that rewrites prompts as it was sent", () => {
  const ask = { prompt: "add a hat", title: "add a hat", image: "data:", width: 64, height: 64 };
  const enhance = (model: Model) => editRequest(model, ask).enhance_prompt;
  assert.equal(enhance(editModels({ ...status, supports_prompt_upsampler: true }, [], [])[0]), false);
  assert.equal(enhance(editModels(status, [], [])[0]), undefined);
  const remote = { workflows: ["edit"], defaults: {}, conditioning: {} };
  assert.equal(enhance(editModels(null, [], [{ ...hosted, remote }])[0]), false);
  assert.equal(enhance(editModels(null, [], [hosted])[0]), undefined);
});

test("an edit sent while its model downloads runs once it loads, and stopping never loads it", async () => {
  const calls: unknown[][] = [];
  const downloads = loadWithStubs<{ useEditDownload: zustand.StoreApi<{ now: { onDisk: () => void } | null }> }>(
    new URL("../src/features/images/edit-bar/edit-download.ts", import.meta.url),
    { zustand },
  );
  const job = loadWithStubs<{
    fetchEditModel: (offer: object) => Model;
    startEdit: (ask: object) => Promise<boolean>;
    stopEdit: () => void;
  }>(new URL("../src/features/images/edit-bar/edit-job.ts", import.meta.url), {
    zustand,
    "@/components/image-viewer": {},
    "@/features/auth": { getAuthSessionEpoch: () => 1 },
    "@/i18n": { translate: (key: string) => key },
    "@/lib/toast": { toast: { success: () => {}, error: (...said: unknown[]) => calls.push(["error", ...said]) } },
    "../api": {
      loadDiffusionModel: async (body: { local_files_only?: boolean }) => calls.push(["load", body.local_files_only]),
      getDiffusionLoadProgress: async () => ({ phase: "ready" }),
      getDiffusionStatus: async () => status,
      enqueueDiffusionImage: async (body: object) => (calls.push(["edit", body]), { status: "cancelled" }),
    },
    "../connection-cancel": {},
    "./edit-download": downloads,
    "./edit-models": { arrivingModel: (now: object) => ({ kind: "arriving", ...now }), editWorkflow: () => "edit" },
  });
  const send = () => {
    const model = job.fetchEditModel({ id: "a", label: "A", detail: null, body: {}, entries: [{}] });
    return job.startEdit({ key: "k", tool: "describe", model, request: (target: Model) => target.kind });
  };
  const stopped = send();
  job.stopEdit();
  assert.equal(await stopped, false);
  assert.deepEqual(calls, []);
  const edit = send();
  downloads.useEditDownload.getState().now?.onDisk();
  await edit;
  assert.deepEqual(calls, [["load", true], ["edit", "loaded"]]);
  assert.equal(downloads.useEditDownload.getState().now, null);
});

test("an edit never goes on in the next account after a sign-out", async () => {
  let epoch = 1;
  const calls: string[] = [];
  const { startEdit } = loadWithStubs<{ startEdit: (ask: object) => Promise<boolean> }>(
    new URL("../src/features/images/edit-bar/edit-job.ts", import.meta.url),
    {
      zustand,
      "@/components/image-viewer": {},
      "@/features/auth": { getAuthSessionEpoch: () => epoch },
      "@/i18n": { translate: (key: string) => key },
      "@/lib/toast": { toast: { error: () => calls.push("error") } },
      "../api": {
        enqueueDiffusionImage: async () => calls.push("queued"),
        generateDiffusionImage: async () => {
          calls.push("drawn");
          epoch += 1;
          return { images: [{ id: "a" }] };
        },
        getGenerateProgress: async () => null,
      },
      "../connection-cancel": {},
      "./edit-download": { useEditDownload: { getState: () => ({ now: null }) } },
      "./edit-models": {},
    },
  );
  const ask = { key: "k", tool: "erase", request: () => ({}) };
  const loading = Promise.resolve().then(() => {
    epoch += 1;
    return { kind: "loaded" };
  });
  assert.equal(await startEdit({ ...ask, model: { kind: "arriving", ready: loading } }), false);
  assert.equal(calls.length, 0);
  const finish = async (made: object) => (calls.push("saved"), made);
  assert.equal(await startEdit({ ...ask, model: { kind: "connected" }, finish }), false);
  assert.deepEqual(calls, ["drawn"]);
  assert.match(readSrc("features/images/edit-bar/image-edit-bar.tsx"), /await finished\(\);\n\s*stillOurs\(\);\n[^;]*saveCopy\(/);
});

test("a model on another computer takes the extra pictures it takes there", () => {
  const { maxReferences } = loadWithStubs<{ maxReferences: (model: object) => number }>(
    new URL("../src/features/images/edit-bar/edit-models.ts", import.meta.url),
    {
      react: {},
      "../api": {},
      "../connected-models-api": {},
      "../edit-conditioning": conditioning,
      "../image-size": sizes,
      "../lib/connected-models": connected,
      "./edit-download": {},
    },
  );
  const klein = (workflows: string[]) => ({
    kind: "connected",
    source: { remote: { workflows, conditioning: { max_condition_images: 4, unified_edit: false, multi_image_edit: false } } },
  });
  assert.equal(maxReferences(klein(["txt2img", "reference"])), 3);
  assert.equal(maxReferences(klein(["txt2img", "edit"])), 0);
});

test("an erase leaves the clear parts of a picture clear", () => {
  const source = Uint8ClampedArray.from([9, 9, 9, 255, 0, 0, 0, 0, 40, 50, 60, 128, 7, 7, 7, 255]);
  const patched = Uint8ClampedArray.from([9, 9, 9, 255, 255, 255, 255, 255, 147, 152, 157, 255, 80, 80, 80, 255]);
  const cover = Uint8ClampedArray.from([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255]);
  edit.keepClear(patched, source, cover);
  assert.deepEqual([...patched], [9, 9, 9, 255, 0, 0, 0, 0, 40, 50, 60, 128, 80, 80, 80, 255]);
  const bar = readSrc("features/images/edit-bar/image-edit-bar.tsx");
  assert.match(bar, /erasedFrom\(source, /);
});

test("an edit finished after moving to another picture lands beside its own original", async () => {
  type Shown = { key: string; galleryId?: string; madeFrom?: string };
  const { useImageViewerStore: viewer } = loadWithStubs<{
    useImageViewerStore: zustand.StoreApi<{
      images: Shown[];
      index: number;
      show: (images: Shown[], index: number) => void;
      add: (key: string, image: Shown) => void;
    }>;
  }>(new URL("../src/components/image-viewer.tsx", import.meta.url), {
    zustand,
    react: { lazy: () => null },
    "react/jsx-runtime": {},
    "@/features/auth/session-events": {},
  });
  const job = loadWithStubs<{
    setEditHost: (host: { key: string; onEdited: (image: { id: string }, show: boolean, from: string) => void }) => void;
    keepCopy: (key: string, copy: object) => Promise<boolean>;
  }>(new URL("../src/features/images/edit-bar/edit-job.ts", import.meta.url), {
    zustand,
    "@/components/image-viewer": {},
    "@/features/auth": { getAuthSessionEpoch: () => 1, authFetch: async () => ({}) },
    "@/i18n": { translate: (key: string) => key },
    "@/lib/toast": { toast: { success: () => {} } },
    "../api": { parseJson: async () => ({ id: "a2" }) },
    "../connection-cancel": {},
    "./edit-download": {},
    "./edit-models": {},
  });
  viewer.getState().show([{ key: "image:g1", galleryId: "g1" }], 0);
  viewer.getState().add("g1", { key: "image:g2" });
  assert.deepEqual(viewer.getState().images.map(({ key, madeFrom }) => [key, madeFrom]), [["image:g1", undefined], ["image:g2", "image:g1"]]);
  viewer.getState().show([{ key: "a" }, { key: "b" }], 1);
  job.setEditHost({ key: "b", onEdited: (image, _show, from) => viewer.getState().add(from, { key: image.id }) });
  assert.ok(await job.keepCopy("a", {}));
  const { images, index } = viewer.getState();
  assert.deepEqual(images.map(({ key, madeFrom }) => [key, madeFrom]), [["a", undefined], ["a2", "a"], ["b", undefined]]);
  assert.equal(images[index].key, "b");
  const dialog = readSrc("components/image-viewer-dialog.tsx");
  assert.match(dialog, /onEdited: \(edited, _show, from\) =>[\s\S]*?add\(from, galleryViewerImage\(edited\)\)/);
});
