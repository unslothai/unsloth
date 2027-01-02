// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";
import * as zustand from "zustand";
import * as conditioning from "../src/features/images/edit-conditioning.ts";
import * as edit from "../src/features/images/edit-bar/edit-geometry.ts";
import * as defaults from "../src/features/images/image-generation-defaults.ts";
import * as saved from "../src/features/media-catalog/saved-settings-store.ts";
import * as sizes from "../src/features/images/image-size.ts";
import * as connected from "../src/features/images/lib/connected-models.ts";
import { jsxRuntime, open, type Props, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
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
  assert.ok(edit.patchIn(own, picture(40, 1, () => [112, 132, 212]), alpha(15, 25), alpha(8, 32), 40));
  assert.deepEqual(own, picture(40, 1, () => [100, 120, 200]));
  const grain = picture(40, 1, (x) => (x % 2 ? [255, 255, 255] : [0, 0, 0]));
  const coarse = picture(40, 1, () => [128, 128, 128]);
  assert.ok(edit.patchIn(grain.slice(), coarse, alpha(15, 25), alpha(8, 32), 40, coarse), "a fine grain the model cannot draw is not a difference");
  assert.equal(edit.patchIn(original, picture(40, 1, (x) => (x % 2 ? [255, 255, 255] : [0, 0, 0])), alpha(15, 25), alpha(8, 32), 40), false);
});

const area = (width: number, height: number, inside: (x: number, y: number) => boolean) =>
  picture(width, height, () => [0, 0, 0]).map((v, i) => (i % 4 === 3 && !inside((i >> 2) % width, Math.floor((i >> 2) / width)) ? 0 : v));

test("an erased place in a sky fits on every side, also where the model's tones are off differently", () => {
  const [w, h] = [160, 120];
  const sky = (x: number, y: number) => [120 + y / 4, 150 + x / 8, 210];
  const own = picture(w, h, sky);
  const made = picture(w, h, (x, y) => [sky(x, y)[0] + (x - 80) / 12, sky(x, y)[1] - (y - 60) / 10, 204]);
  const cover = area(w, h, (x, y) => x >= 50 && x < 110 && y >= 40 && y < 80);
  const ring = area(w, h, (x, y) => x >= 30 && x < 130 && y >= 25 && y < 95);
  assert.ok(edit.patchIn(own, made, cover, ring, w));
  let worst = 0;
  const clean = picture(w, h, sky);
  for (let i = 0; i < own.length; i++) if (i % 4 < 3) worst = Math.max(worst, Math.abs(own[i] - clean[i]));
  assert.ok(worst <= 1, `${worst} of 255`);
});

test("a picture that was extended keeps its own pixels, and what is new takes their tones", () => {
  const [w, h] = [200, 100];
  const inner = { left: 50, top: 0, width: 100, height: 100 };
  const { cover, ring } = edit.grownArea(w, h, inner);
  const scene = (x: number) => [100, 120, x % 2 ? 160 : 140];
  const own = picture(w, h, (x) => (x >= 50 && x < 150 ? scene(x) : [128, 128, 128]));
  assert.ok(edit.patchIn(own, picture(w, h, () => [106, 117, 150]), cover, ring, w));
  for (let x = 55; x < 145; x++) assert.deepEqual(pixel(own, 50 * w + x).slice(0, 3), scene(x));
  for (const x of [0, 40, 160, 199]) assert.deepEqual(pixel(own, 50 * w + x).slice(0, 3), [100, 120, 150]);
  assert.equal(cover[3 + 4 * 100], 0, "the top edge did not grow, so it is not softened");
});

test("a new side that came back in the fill colour is seen, a gray picture is not taken for one", () => {
  const [w, h] = [160, 90];
  const inner = { left: 35, top: 0, width: 90, height: 90 };
  const inside = (x: number) => x >= 35 && x < 125;
  const scene = (x: number, y: number) => [40 + x, 200 - y, 90];
  const made = (side: (x: number, y: number) => Rgb) => picture(w, h, (x, y) => (inside(x) ? scene(x, y) : side(x, y)));
  const own = made(() => [128, 128, 128]);
  const seen = (data: Uint8ClampedArray, original = own) => edit.sideNotDrawn(data, original, w, h, inner);
  assert.ok(seen(own));
  assert.ok(seen(made((x, y) => [120 + (x % 8), 134, 128 + (y % 9)])), "the model's gray is not exact");
  assert.ok(seen(made((x, y) => (x < 35 ? scene(x, y) : [128, 128, 128]))), "one side is enough");
  assert.ok(!seen(made(scene)));
  assert.ok(!seen(made((x, y) => (y % 10 === 0 ? [128, 128, 128] : scene(x, y)))), "some gray belongs to a scene");
  const studio = picture(w, h, (x) => (x > 60 && x < 100 ? [200, 30, 30] : [128, 128, 128]));
  assert.ok(!seen(studio, studio), "a gray backdrop goes on as gray");
  const wall = (part: number) => (x: number, y: number) => (y < h * part ? [128, 128, 128] : scene(x, y));
  const beside = picture(w, h, (x, y) => (inside(x) ? wall(0.45)(x, y) : [128, 128, 128]));
  assert.ok(seen(beside, beside), "an edge that is partly gray does not explain a side that is all gray");
  assert.ok(!seen(picture(w, h, wall(0.45)), beside));
  const above = { left: 0, top: 20, width: 160, height: 50 };
  const tall = picture(w, h, (x, y) => (y >= 20 && y < 70 ? scene(x, y) : [128, 128, 128]));
  assert.ok(edit.sideNotDrawn(tall, tall, w, h, above));
});

test("marks reach the model as notes, plain words untouched", () => {
  const at = { x: 0.5, y: 0.5 };
  assert.equal(edit.describePrompt(" make it night ", { drawn: false, pins: [] }), "make it night");
  assert.match(edit.describePrompt("add a hat", { drawn: true, pins: [] }), /^add a hat\n[^]*hand-drawn marks/);
  const pins = [{ id: 1, at, text: "red" }, { id: 2, at, text: "blue" }];
  assert.match(edit.describePrompt("", { drawn: false, pins }), /^At pin 1: red\nAt pin 2: blue\n/);
});

const mediaNames = await import("../src/lib/loaded-media-name.ts");
const loadTarget = await import("../src/lib/diffusion-pipeline-load-target.ts");
type Model = { kind: string; id: string; label: string };
const models = loadWithStubs<{
  chosenModel: (models: Model[], picked: { id: string; over: string | null } | null, known: boolean) => Model | null;
  storedPick: (text: string | null) => { id: string; over: string | null } | null;
  missingPick: (models: Model[], picked: { id: string; over: string | null; also?: string } | null) => object | null;
  editModels: (status: object | null, downloaded: object[], connected: object[]) => Model[];
  editRequest: (model: Model, ask: object) => Record<string, unknown>;
  maxReferences: (model: object) => number;
  checkReferences: (model: object, count: number) => void;
}>(new URL("../src/features/images/edit-bar/edit-models.ts", import.meta.url), {
  react: {},
  "../api": {},
  "../connected-models-api": {},
  "../edit-conditioning": conditioning,
  "../image-size": sizes,
  "../image-generation-defaults": defaults,
  "@/features/media-catalog/saved-settings-store": saved,
  "../lib/connected-models": connected,
  "./edit-download": {},
  "@/i18n": { translate: (key: string) => key },
  "@/lib/loaded-media-name": mediaNames,
});
const { checkReferences, editModels, editRequest, maxReferences } = models;
const status = { loaded: true, repo_id: "u/klein", gguf_filename: "q4.gguf", family: "flux.3-klein", workflows: ["txt2img", "edit"] };
const onDisk = { name: "u/klein", model_path: "u/klein", gguf_filename: "q4.gguf", loaded: true };
const hosted = { provider_id: "p1", provider_name: "OpenAI", id: "gpt-image", label: "GPT Image", max_inputs: 16, choices: [] };

test("only models that can edit are offered, and a pick survives its load", () => {
  assert.deepEqual(editModels(status, [onDisk], [hosted]).map((model) => model.kind), ["loaded", "connected"]);
  assert.equal(editModels(null, [onDisk], [])[0].id, editModels(status, [onDisk], [])[0].id);
  assert.deepEqual(editModels(status, [], [hosted]).map(({ label }) => label), ["klein", "GPT Image"], "as the prompt bar names a loaded one");
  assert.deepEqual(editModels({ ...status, workflows: ["txt2img"] }, [], [{ ...hosted, remote: { workflows: ["txt2img"] } }]), []);
  const layered = { family: "qwen-image-layered", workflows: ["edit"] };
  assert.deepEqual(editModels({ ...status, ...layered }, [], [{ ...hosted, remote: layered }]), [], "its first layer is no edited picture");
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

test("the loaded model must accept all the references in an edit", () => {
  const request = (limit: number, references: string[]) => {
    const conditioning = { multi_image_edit: true, max_condition_images: limit + 1 };
    const [model] = editModels({ ...status, conditioning }, [], []);
    return editRequest(model, { prompt: "Edit", title: "Edit", image: "data:", width: 768, height: 512, references });
  };
  assert.throws(() => request(0, ["a"]), /noReferences/);
  assert.throws(() => request(2, ["a", "b", "c"]), /referenceLimit/);
  assert.equal(request(0, []).reference_images, undefined);
  assert.deepEqual(request(2, ["a", "b"]).reference_images, ["a", "b"]);
  assert.deepEqual(request(3, ["a", "b", "c"]).reference_images, ["a", "b", "c"]);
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

type Job = {
  NotDrawn: new () => Error;
  fetchEditModel: (offer: object) => Model;
  startEdit: (ask: object) => Promise<boolean>;
  stopEdit: () => void;
  setEditHost: (host: object) => () => void;
  keepCopy: (key: string, copy: object) => Promise<boolean>;
};
const connectionRun = loadWithStubs(new URL("../src/features/images/connection-run.ts", import.meta.url), {
  "@/i18n": { translate: (key: string) => key },
  "./api": { GenerateResponseLostError: class extends Error {} },
});

const editJob = (stubs: Record<string, unknown>) =>
  loadWithStubs<Job>(new URL("../src/features/images/edit-bar/edit-job.ts", import.meta.url), {
    zustand,
    "@/features/media-catalog/saved-model-settings": { loadSavedModelSettings: async () => {} },
    "@/components/image-viewer": { placeEdit: async () => {}, retainPhoto: () => {} },
    "@/features/auth": { getAuthSessionEpoch: () => 1, authFetch: async () => ({}) },
    "@/i18n": { translate: (key: string) => key },
    "../connection-cancel": {},
    "../connection-run": connectionRun,
    "./edit-download": {},
    "./edit-models": models,
    "@/lib/diffusion-pipeline-load-target": loadTarget,
    "./edit-unfinished": { unfinishedKey: () => "k1", rememberEdit: () => {}, forgetEdit: () => {} },
    "@/lib/gallery-flags": { notifyGalleryChanged: () => {} },
    ...stubs,
  });

test("the first viewer edit waits for the checkpoint's saved quality and keeps the source size", async (t) => {
  t.after(() => saved.setSavedSettings(null));
  const ask = { prompt: "Edit", title: "Edit", image: "data:", width: 768, height: 512 };
  const quality = (model: Model) => {
    const { steps, guidance, width, height } = editRequest(model, ask);
    return [steps, guidance, width, height];
  };
  const local = { ...status, display_repo_id: "studio/models", repo_id: "/cache/weights" };
  const [picked] = editModels(local, [], []);
  const sent: unknown[] = [];
  const job = editJob({
    "@/lib/toast": { toast: { error: assert.fail } },
    "@/features/media-catalog/saved-model-settings": {
      loadSavedModelSettings: async () => {
        await Promise.resolve();
        saved.setSavedSettings({
          image: [{ model: "studio/models/q4.gguf", steps: 13, guidance: 3.5, width: 1024, height: 1024 }],
        });
      },
    },
    "../api": { enqueueDiffusionImage: async (body: unknown) => (sent.push(body), { status: "cancelled" }) },
  });
  await job.startEdit({ key: "k", tool: "describe", model: picked, request: quality });
  assert.deepEqual(sent, [[13, 3.5, 768, 512]]);
  const [other] = editModels({ ...local, gguf_filename: "other.gguf" }, [], []);
  assert.deepEqual(quality(other), [undefined, undefined, 768, 512]);
  const [limited] = editModels({
    ...local, family: "minimax-h3-image", supports_guidance: false, generation_defaults: { guidance: 1 },
  }, [], []);
  assert.deepEqual(quality(limited).slice(0, 2), [6, 1]);
  saved.setSavedSettings(null);
  assert.deepEqual(quality(picked), [undefined, undefined, 768, 512]);
});

test("an edit sent while its model downloads runs once it loads, and stopping never loads it", async () => {
  const calls: unknown[][] = [];
  const downloads = loadWithStubs<{ useEditDownload: zustand.StoreApi<{ now: { onDisk: () => void } | null }> }>(
    new URL("../src/features/images/edit-bar/edit-download.ts", import.meta.url),
    { zustand, "@/lib/diffusion-pipeline-load-target": loadTarget },
  );
  const job = editJob({
    "@/lib/toast": { toast: { success: () => {}, error: (...said: unknown[]) => calls.push(["error", ...said]) } },
    "../api": {
      loadDiffusionModel: async (body: { local_files_only?: boolean }) => calls.push(["load", body.local_files_only]),
      getDiffusionLoadProgress: async () => ({ phase: "ready" }),
      getDiffusionStatus: async () => status,
      enqueueDiffusionImage: async (body: object) => (calls.push(["edit", body]), { status: "cancelled" }),
    },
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

test("files a downloaded model still needs are fetched before its load, which makes room for it", async () => {
  type Now = { offer: { entries: { repoId: string }[] }; onDisk: () => void; failed: () => void };
  const downloads = loadWithStubs<{ useEditDownload: zustand.StoreApi<{ now: Now | null }> }>(
    new URL("../src/features/images/edit-bar/edit-download.ts", import.meta.url),
    { zustand, "@/lib/diffusion-pipeline-load-target": loadTarget },
  );
  const now = () => downloads.useEditDownload.getState().now;
  const calls: unknown[][] = [];
  let plan: object | null = null;
  const job = editJob({
    "@/lib/toast": { toast: { success: () => {}, error: (...said: unknown[]) => calls.push(["error", ...said]) } },
    "../api": {
      getDiffusionDownloadPlan: async (body: { model_path: string }) => {
        calls.push(["plan", body.model_path]);
        if (!plan) throw new Error("offline");
        return plan;
      },
      loadDiffusionModel: async (body: { local_files_only?: boolean }) => calls.push(["load", body.local_files_only]),
      getDiffusionLoadProgress: async () => ({ phase: "ready" }),
      getDiffusionStatus: async () => status,
      enqueueDiffusionImage: async () => ({ status: "cancelled" }),
    },
    "./edit-download": downloads,
  });
  const [model] = editModels(null, [{ ...onDisk, loaded: false }], []);
  const send = async () => {
    calls.length = 0;
    const edit = job.startEdit({ key: "k", tool: "describe", model, request: () => ({}) });
    await new Promise((resolve) => setTimeout(resolve));
    return edit;
  };
  const entry = { repo_id: "u/encoder", files: ["a"], bytes: 5, gguf_filename: null, checkpoint: false };

  plan = { entries: [entry] };
  const edit = job.startEdit({ key: "k", tool: "describe", model, request: () => ({}) });
  await new Promise((resolve) => setTimeout(resolve));
  assert.deepEqual(calls, [["plan", "u/klein"]], "no load while the files are on their way");
  assert.deepEqual(now()?.offer.entries.map(({ repoId }) => repoId), ["u/encoder"]);
  now()?.onDisk();
  await edit;
  assert.deepEqual(calls, [["plan", "u/klein"], ["load", true]]);

  calls.length = 0;
  const stopped = job.startEdit({ key: "k", tool: "describe", model, request: () => ({}) });
  await new Promise((resolve) => setTimeout(resolve));
  job.stopEdit();
  assert.equal(await stopped, false);
  assert.deepEqual(calls, [["plan", "u/klein"]], "stopped: nothing was unloaded, and nothing failed");

  calls.length = 0;
  const failed = job.startEdit({ key: "k", tool: "describe", model, request: () => ({}) });
  await new Promise((resolve) => setTimeout(resolve));
  now()?.failed();
  assert.equal(await failed, false);
  assert.deepEqual(calls.map(([what]) => what), ["plan", "error"], "a failed download is said once, and nothing was unloaded");
  assert.equal(now(), null);

  plan = { entries: [] };
  await send();
  assert.deepEqual(calls, [["plan", "u/klein"], ["load", undefined]]);
  plan = null;
  await send();
  assert.deepEqual(calls, [["plan", "u/klein"], ["load", undefined]], "without an answer the load decides, as before");
});

test("an edit never goes on in the next account after a sign-out", async () => {
  let epoch = 1;
  const calls: string[] = [];
  const { startEdit } = editJob({
    "@/features/auth": { getAuthSessionEpoch: () => epoch },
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
    "./edit-download": { useEditDownload: { getState: () => ({ now: null }) } },
  });
  const ask = { key: "k", tool: "erase", request: () => ({}) };
  const loading = Promise.resolve().then(() => {
    epoch += 1;
    return { kind: "loaded" };
  });
  assert.equal(await startEdit({ ...ask, model: { kind: "arriving", ready: loading } }), false);
  assert.equal(calls.length, 0);
  const finish = { run: async (made: object) => (calls.push("saved"), made), later: {} };
  assert.equal(await startEdit({ ...ask, model: { kind: "connected" }, finish }), false);
  assert.deepEqual(calls, ["drawn"]);
  assert.match(readSrc("features/images/edit-bar/edit-finish.ts"), /await goOn\(\);\n[^;]*saveCopy\(/);
});

test("a model on another computer takes the extra pictures it takes there", () => {
  const klein = (workflows: string[]) => ({
    kind: "connected",
    source: { remote: { workflows, conditioning: { max_condition_images: 4, unified_edit: false, multi_image_edit: false } } },
  });
  assert.equal(maxReferences(klein(["txt2img", "reference"])), 3);
  assert.equal(maxReferences(klein(["txt2img", "edit"])), 0);
});

test("a downloaded model takes as many extra pictures before its load as after it", () => {
  const extra = (most?: number | null) => maxReferences(editModels(null, [{ ...onDisk, max_condition_images: most }], [])[0]);
  assert.deepEqual([extra(1), extra(3), extra(10)], [0, 2, 9]);
  assert.deepEqual([extra(null), extra()], [3, 3], "a server that does not say");

  const [kontext] = editModels(null, [{ ...onDisk, max_condition_images: 1 }], []);
  checkReferences(kontext, 0);
  assert.throws(() => checkReferences(kontext, 1), /noReferences/);
  const [edit2511] = editModels(null, [{ ...onDisk, max_condition_images: 3 }], []);
  checkReferences(edit2511, 2);
  assert.throws(() => checkReferences(edit2511, 3), /referenceLimit/);
  const send = /const sendWith = [\s\S]*?\n {2}};/.exec(readSrc("features/images/edit-bar/image-edit-bar.tsx"))?.[0] ?? "";
  const [checked, started] = [send.indexOf("checkReferences(model, urls.length)"), send.indexOf("startEdit(")];
  assert.ok(checked > 0 && checked < started, "said before the model loads");
});

test("an erase leaves the clear parts of a picture clear", () => {
  const source = Uint8ClampedArray.from([9, 9, 9, 255, 0, 0, 0, 0, 40, 50, 60, 128, 7, 7, 7, 255]);
  const patched = Uint8ClampedArray.from([9, 9, 9, 255, 255, 255, 255, 255, 147, 152, 157, 255, 80, 80, 80, 255]);
  const cover = Uint8ClampedArray.from([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255]);
  edit.keepClear(patched, source, cover);
  assert.deepEqual([...patched], [9, 9, 9, 255, 0, 0, 0, 0, 40, 50, 60, 128, 80, 80, 80, 255]);
  assert.match(readSrc("features/images/edit-bar/image-edit-bar.tsx"), /finishWith\(source, from, \{ tool: "erase"/);
  assert.match(readSrc("features/images/edit-bar/edit-finish.ts"), /erasedFrom\(source, /);
});

test("an edit finished after moving to another picture lands beside its own original", async () => {
  const landed: unknown[] = [];
  const job = editJob({
    "@/lib/toast": { toast: { success: () => {} } },
    "../api": { parseJson: async () => ({ id: "a2" }) },
  });
  job.setEditHost({ key: "b", onEdited: (image: { id: string }, _show: boolean, from: string) => landed.push([image.id, from]) });
  assert.ok(await job.keepCopy("a", {}));
  assert.deepEqual(landed, [["a2", "a"]]);
  assert.match(readSrc("components/image-viewer-dialog.tsx"), /onEdited: \(edited, _show, from\) =>[\s\S]*?add\(from, galleryViewerImage\(edited\)\)/);
});

test("a picture never goes to a connected model the user did not pick", () => {
  const chosenModel = (offered: Model[], id: string | null, listed: boolean) =>
    models.chosenModel(offered, models.storedPick(id), listed);
  const [cloud] = editModels(null, [], [hosted]);
  const local = editModels(status, [onDisk], [])[0];
  assert.equal(chosenModel([cloud], local.id, false), null, "the local models are not listed yet");
  assert.equal(chosenModel([cloud], null, false), null);
  assert.equal(chosenModel([cloud], local.id, true), null, "the picked local model is gone");
  assert.equal(chosenModel([cloud], null, true), cloud);
  assert.equal(models.chosenModel([local, cloud], { id: cloud.id, over: local.id }, false), cloud);
  assert.equal(chosenModel([local, cloud], "local:gone:", true), local);
});

test("no other model takes the place of the picked one: Send says that it cannot be used", () => {
  const { chosenModel, missingPick } = models;
  const klein = { ...onDisk, loaded: false };
  const turbo = { id: "local:Qwen/turbo:", over: null };
  assert.equal(chosenModel(editModels(null, [klein], [hosted]), turbo, true), null);
  assert.equal(missingPick(editModels(null, [klein], [hosted]), turbo), turbo);
  const [loaded] = editModels(status, [onDisk], []);
  assert.equal(chosenModel([loaded], { ...turbo, over: loaded.id }, true), null, "picked while the loaded one was there");
  assert.equal(chosenModel([loaded], turbo, true), loaded, "loaded after the pick");
  assert.equal(missingPick([loaded], turbo), null);
  assert.equal(missingPick(editModels(null, [klein], []), null), null, "nothing was picked");
  const cloud = { id: "p1:gone", over: null };
  assert.equal(chosenModel(editModels(null, [klein], []), cloud, true), null);

  const bar = readSrc("features/images/edit-bar/image-edit-bar.tsx");
  assert.match(bar, /if \(gone\) toast\.info\(t\("imageEdit\.pickGone", \{ model: gone \}\)\);\s*setWaiting/);
});

test("a pick finds its model under the name it had while loaded and the one it has on disk", () => {
  const { chosenModel, storedPick } = models;
  const row = { model_path: "Qwen/turbo", repo_id: "unsloth/turbo-FP8", gguf_filename: null };
  const [loaded] = editModels({ ...status, repo_id: "unsloth/turbo", gguf_filename: null }, [{ ...row, loaded: true }], []);
  const { id, also } = loaded as Model & { also?: string };
  const picked = { id, over: id, also };
  const later = editModels(null, [{ ...row, loaded: false }, { ...onDisk, loaded: false }], []);
  assert.equal(chosenModel(later, picked, true), later[0]);
  assert.equal(chosenModel(later, { id: "local:unsloth/turbo-FP8:", over: null }, true), later[0]);
  assert.deepEqual(storedPick(JSON.stringify({ ...picked, label: "Turbo" })), { ...picked, label: "Turbo" });
});

test("the loaded model edits, unless another one was picked while it was loaded", () => {
  const { chosenModel, storedPick } = models;
  const other = { name: "u/other", model_path: "u/other", repo_id: "u/other", gguf_filename: null };
  const offered = editModels(status, [onDisk, other], [hosted]);
  const [loaded, second, cloud] = offered;
  assert.equal(second.label, "other");
  assert.equal(chosenModel(offered, { id: second.id, over: null }, true), loaded, "a pick of an earlier day");
  assert.equal(chosenModel(offered, { id: cloud.id, over: "local:gone:" }, true), loaded);
  assert.equal(chosenModel(offered, { id: second.id, over: loaded.id }, true), second);
  assert.equal(chosenModel(editModels(null, [onDisk, other], []), { id: second.id, over: loaded.id }, true)?.id, second.id);
  assert.deepEqual(storedPick('{"id":"a","over":"b"}'), { id: "a", over: "b" });
  assert.deepEqual([storedPick("{broken"), storedPick(null)], [null, null]);
});

const offerStubs = Object.fromEntries(
  ["@hugeicons/core-free-icons", "@hugeicons/react", "react", "@/components/ui/button", "@/components/ui/dropdown-menu", "@/components/ui/info-hint", "@/features/hub/download-manager", "@/features/hub/stores/hf-token-store", "@/features/media-catalog/use-media-catalog", "@/features/media-catalog/use-starter-cards", "@/features/model-picker/components/model-selector/model-catalog", "@/hooks/use-host-class", "@/i18n", "@/lib/loaded-media-name", "@/lib/diffusion-pipeline-load-target", "@/lib/plan-refusal", "./edit-download", "../api", "../examples/fox-watercolor.webp", "../examples/fox.webp", "../lib/model-note", "./edit-offer.css", "react/jsx-runtime"].map((name) => [name, {}]),
);

test("an offered model says in one short line whether it fits, in every language", () => {
  const offer = readSrc("features/images/edit-bar/edit-offer.tsx");
  assert.match(offer, /className=\{wraps \? "text-balance" : "min-w-0 truncate"\}/);
  const locales = readdirSync(new URL("../src/i18n/locales/", import.meta.url));
  const lines = locales.flatMap((file) => /fitsWithMemory: "(.*)"/.exec(readSrc(`i18n/locales/${file}`))?.[1] ?? []);
  assert.ok(lines.length > 20 && lines.includes("Fits but a little slower"));
  for (const line of lines) assert.ok(line.length <= 36, line);
});

test("other models are offered beside the listed ones, but not while one is arriving", () => {
  const { editOffers } = loadWithStubs<{
    editOffers: (cards: object[], models: Model[], edits: (id: string) => boolean) => { option: { id: string } }[];
  }>(new URL("../src/features/images/edit-bar/edit-offer.tsx", import.meta.url), offerStubs);
  const card = (id: string, workflow = "create") => ({ entry: { id, workflow }, option: { id, meta: {} } });
  const cards = [card("u/klein"), card("u/both"), card("u/draws"), card("u/edits", "edit")];
  const offered = (models: Model[]) => editOffers(cards, models, (id) => id !== "u/draws" && id !== "u/edits").map(({ option }) => option.id);
  const listed = editModels(status, [onDisk], []);
  assert.deepEqual(offered(listed), ["u/both", "u/edits"]);
  assert.deepEqual(offered([]), ["u/klein", "u/both", "u/edits"]);
  assert.deepEqual(offered([{ kind: "arriving", id: "local:u/both:", label: "both" }, ...listed]), []);
});

test("an edit says where its picture came from, and which unsaved chat it belongs to", () => {
  const ask = { prompt: "a", title: "a", image: "data:marked", width: 64, height: 64 };
  const [model] = editModels(status, [], []);
  const sent = (from: object) => {
    const { source_image_id, source_image, temporary_chat } = editRequest(model, { ...ask, from });
    return [source_image_id, source_image, temporary_chat];
  };
  assert.deepEqual(sent({ original: "data:clean", temporaryChat: "" }), [undefined, "data:clean", ""]);
  assert.deepEqual(sent({ galleryId: "g", original: "data:clean" }), ["g", undefined, undefined]);
});

test("erasing in the clear part of a cut-out picture leaves it clear, inside the picture a model fills it", () => {
  const alpha = (values: number[]) => Uint8ClampedArray.from(values.flatMap((a) => [50, 60, 70, a]));
  const cover = alpha([0, 0, 255, 128, 0, 0]);
  const ring = alpha([0, 255, 255, 255, 255, 0]);
  const cut = alpha([255, 0, 255, 200, 0, 255]);
  assert.ok(edit.clearArea(cut, cover, ring));
  assert.deepEqual([...cut].filter((_, i) => i % 4 === 3), [255, 0, 0, 100, 0, 255]);
  const solid = alpha([0, 255, 255, 255, 255, 0]);
  assert.equal(edit.clearArea(solid, cover, ring), false);
  assert.deepEqual(solid, alpha([0, 255, 255, 255, 255, 0]));
});

test("Stop while the result is being finished saves nothing and removes the model's own picture", async () => {
  const removed: string[] = [];
  const errors: unknown[] = [];
  const made = { id: "raw" };
  const job = editJob({
    "@/lib/toast": { toast: { success: () => errors.push("delivered"), error: (...said: unknown[]) => errors.push(said) } },
    "../api": {
      generateDiffusionImage: async () => ({ images: [made] }),
      enqueueDiffusionImage: async () => ({ id: "j", status: "completed", image_ids: ["raw"] }),
      parseJson: async () => ({ images: [made] }),
      getGenerateProgress: async () => null,
      deleteGalleryImage: async (id: string) => removed.push(id),
    },
    "./edit-download": { useEditDownload: { getState: () => ({ now: null }) } },
  });
  const run = async (picture: object, goOn: () => void) => {
    job.stopEdit();
    goOn();
    return picture;
  };
  const ask = { key: "k", tool: "erase", request: () => ({}), finish: { run, later: {} } };
  assert.equal(await job.startEdit({ ...ask, model: { kind: "loaded" } }), false);
  assert.deepEqual([removed, errors], [["raw"], []]);
  assert.equal(await job.startEdit({ ...ask, model: { kind: "connected" } }), false);
  assert.deepEqual([removed, errors], [["raw"], []], "one that was paid for stays, marked as not finished");
});

test("new sides left empty are drawn once more by a free model, and never ordered again at a provider", async () => {
  const seen: unknown[] = [];
  const again = () => seen.push("again");
  let at = 0;
  let good = 9;
  const make = () => ({ id: `raw${++at}` });
  const job = editJob({
    "@/lib/toast": { toast: { success: () => {}, error: (...said: unknown[]) => seen.push(said) } },
    "../api": {
      generateDiffusionImage: async () => ({ images: [make()] }),
      enqueueDiffusionImage: async (body: { seed: number }) => (seen.push(body.seed), { id: "j", status: "completed", image_ids: [make().id] }),
      parseJson: async () => ({ images: [{ id: `raw${at}` }] }),
      getGenerateProgress: async () => null,
      deleteGalleryImage: async (id: string) => seen.push(`-${id}`),
    },
    "./edit-download": { useEditDownload: { getState: () => ({ now: null }) } },
  });
  job.setEditHost({ key: "k", onEdited: () => seen.push("shown") });
  const run = async (picture: object) => {
    if (at < good) throw new job.NotDrawn();
    return picture;
  };
  let seed = 0;
  const ask = { key: "k", tool: "extend", request: () => ({ seed: ++seed }), finish: { run, later: {} }, again };
  const failed = (action: unknown) => ["imageEdit.notExtended", { description: "imageEdit.notExtendedHint", duration: 20_000, action }];
  assert.equal(await job.startEdit({ ...ask, model: { kind: "loaded" } }), false);
  const [first, second, third, fourth, said] = seen as [number, string, number, string, [string, { action: { onClick: () => void } }]];
  assert.deepEqual([first, second, third, fourth], [1, "-raw1", 2, "-raw2"], "two tries with a seed of their own, neither kept");
  assert.deepEqual(said, failed(said[1].action));
  said[1].action.onClick();
  assert.equal(seen.splice(0).at(-1), "again");
  good = 4;
  assert.equal(await job.startEdit({ ...ask, model: { kind: "loaded" } }), true);
  assert.deepEqual(seen.splice(0), [3, "-raw3", 4, "shown"]);
  good = 9;
  assert.equal(await job.startEdit({ ...ask, model: { kind: "connected", source: { remote: null } } }), false);
  assert.deepEqual([at, seen.length], [5, 1], "one order, kept in the gallery, and a notice");
  assert.equal((seen[0] as [string, { description: string }])[1].description, "imageEdit.notExtendedPaid");
  assert.equal(await job.startEdit({ ...ask, model: { kind: "connected", source: { remote: {} } } }), false);
  assert.deepEqual([at, seen.slice(1, 3)], [7, ["-raw6", "-raw7"]], "the user's own computer charges nothing");
});

test("Stop on an edit a provider has frees the bar at once, and says that the picture is still saved", async () => {
  const said: unknown[] = [];
  let ordered = 1;
  let answer = (_: object) => {};
  const job = editJob({
    "@/lib/gallery-flags": { notifyGalleryChanged: (kind: string) => said.push(`${kind} changed`) },
    "@/lib/toast": { toast: { success: () => {}, info: (text: string) => said.push(text), error: (text: string) => said.push(text) } },
    "../connection-cancel": { cancelConnectionImageGeneration: async () => ({ cancelled: true, ordered }) },
    "../api": {
      generateDiffusionImage: () => new Promise((resolve) => (answer = resolve)),
      getGenerateProgress: async () => null,
    },
    "./edit-download": { useEditDownload: { getState: () => ({ now: null }) } },
  });
  const ask = { key: "k", tool: "describe", request: () => ({}), model: { kind: "connected", source: {} } };
  const running = job.startEdit(ask);
  await Promise.resolve();
  job.stopEdit();
  assert.equal(await running, false);
  assert.deepEqual(said.splice(0), ["imageStop.oneOrdered"]);
  answer({ images: [{ id: "ordered" }] });
  await new Promise((done) => setTimeout(done, 0));
  assert.deepEqual(said.splice(0), ["images changed"], "the gallery lists it without a focus or a reload");
  ordered = 0;
  const close = job.setEditHost({ key: "k", onEdited: () => said.push("shown") });
  const next = job.startEdit(ask);
  await new Promise((done) => setTimeout(done, 5));
  close();
  job.stopEdit();
  await new Promise((done) => setTimeout(done, 1000));
  answer({ images: [{ id: "late" }] });
  assert.deepEqual([await next, said], [true, ["images changed"]], "a completed edit refreshes the gallery after closing");
});

test("leaving a tool drops what was painted for it and keeps the written notes", () => {
  const { useEditSession } = loadWithStubs<{ useEditSession: zustand.StoreApi<Record<string, unknown> & { set: (patch: object) => void; leaveTool: () => void; clear: () => void }> }>(
    new URL("../src/features/images/edit-bar/edit-session.ts", import.meta.url),
    { zustand, "./edit-geometry": edit },
  );
  const at = { x: 0, y: 0 };
  const { set, leaveTool } = useEditSession.getState();
  set({ mode: "erase", erased: [{}], pins: [{ id: 1, at, text: " " }, { id: 2, at, text: "red" }], openPin: 1 });
  leaveTool();
  const { mode, erased, pins, openPin } = useEditSession.getState();
  assert.deepEqual({ mode, erased, pins, openPin }, { mode: null, erased: [], pins: [{ id: 1, at, text: "red" }], openPin: null });
  set({ shrink: 0.4 });
  useEditSession.getState().clear();
  assert.deepEqual([useEditSession.getState().shrink, useEditSession.getState().pins], [0.4, []], "the layer of the shown picture sets the scale");
});

test("the viewer restores each picture's annotations across bar remounts and retires only applied work", async (t) => {
  const session = loadWithStubs<typeof import("../src/features/images/edit-bar/edit-session.ts")>(
    new URL("../src/features/images/edit-bar/edit-session.ts", import.meta.url),
    { zustand, "./edit-geometry": edit },
  );
  const state = session.useEditSession.getState;
  const { set } = state();
  const previous = globalThis.document;
  Object.assign(globalThis, { document: { body: { toggleAttribute() {}, removeAttribute() {} } } });
  t.after(() => Object.assign(globalThis, { document: previous }));
  let finish: (ok: boolean) => void;
  const pending = () => new Promise<boolean>((resolve) => { finish = resolve; });
  const { default: Bar } = loadWithStubs<{ default: (props: Props) => unknown }>(
    new URL("../src/features/images/edit-bar/image-edit-bar.tsx", import.meta.url),
    loose({
      react,
      "react/jsx-runtime": jsxRuntime,
      "@/i18n": { useT: () => (key: string) => key },
      "@/components/image-viewer": { holdMessage: () => () => {} },
      "./edit-session": { ...session, useEditSession: Object.assign(() => state(), { getState: state }) },
      "./edit-models": { useEditModels: () => ({ models: [], model: { kind: "loaded" } }) },
      "./edit-job": { useEditJob: () => null, setEditHost: () => () => {}, startEdit: pending, keepCopy: pending },
      "./edit-canvas": { openPicture: () => ({}), onWhite: () => ({ width: 4, height: 4 }) },
      "../edit-conditioning": { ANNOTATION_COLORS: [] },
    }),
  );
  const annotations = new Map();
  let itemKey = "a";
  const bar = open(Bar, () => ({ itemKey, annotations, title: itemKey, editor: { galleryId: itemKey, read: async () => ({}) } }));
  const show = async (key: string) => {
    itemKey = key;
    await bar.settle();
  };
  const submit = async () => {
    bar.find("form")[0].props.onSubmit({ preventDefault() {} });
    await bar.settle();
  };
  const at = { x: 0.28, y: 0.5 };
  const marks = [{ points: [at], color: "red", width: 0.02 }];
  const pins = [{ id: 1, at, text: "orange" }];
  await show("a");
  set({ marks, mode: "erase", erased: marks, openPin: 1, pins: [{ id: 1, at, text: " " }, { ...pins[0], id: 2 }] });
  bar.close(); // Chat removes the bar while the next file loads.
  await show("b");
  assert.deepEqual([state().marks, state().pins, state().erased, state().mode, state().openPin], [[], [], [], null, null]);
  const blue = [{ id: 1, at, text: "blue" }];
  set({ pins: blue });
  await show("a");
  assert.deepEqual([state().marks, state().pins], [marks, pins]);
  await submit();
  await show("b");
  finish!(false);
  await show("a");
  assert.deepEqual([state().marks, state().pins], [marks, pins], "failed or stopped");
  await submit();
  await show("b");
  finish!(true);
  await bar.settle();
  assert.deepEqual(state().pins, blue);
  await show("a");
  assert.deepEqual([state().marks, state().pins], [[], []], "applied while viewing b");
  set({ mode: "markup", marks });
  await bar.settle();
  await bar.click("imageEdit.saveCopycommon.save");
  set({ marks: [...marks, ...marks] });
  finish!(true);
  await bar.settle();
  assert.equal(state().marks.length, 2, "drawing continued during save");
  await bar.click("imageEdit.saveCopycommon.save");
  finish!(true);
  await bar.settle();
  assert.deepEqual(state().marks, [], "successful save");
  await show("b");
  set({ pins: [] });
  await show("a");
  await show("b");
  assert.deepEqual(state().pins, [], "explicit Clear");
  bar.close();
});

test("a queued edit the server no longer knows is reported, and one lost answer does not end a load", async () => {
  const said: unknown[] = [];
  let asked = 0;
  const job = editJob({
    "@/lib/toast": { toast: { error: (...words: unknown[]) => said.push(words) } },
    "../api": {
      getDiffusionDownloadPlan: async () => ({ entries: [] }),
      loadDiffusionModel: async () => {},
      getDiffusionLoadProgress: async () => {
        asked += 1;
        if (asked === 1) throw new Error("network");
        return { phase: "ready" };
      },
      getDiffusionStatus: async () => status,
      enqueueDiffusionImage: async () => ({ id: "j", status: "queued" }),
      listDiffusionQueue: async () => [],
    },
    "./edit-download": { useEditDownload: { getState: () => ({ now: null }) } },
  });
  const model = { kind: "downloaded", id: "a", label: "A", detail: null, source: {} };
  assert.equal(await job.startEdit({ key: "k", tool: "describe", model, request: () => ({}) }), false);
  assert.deepEqual([asked, said], [2, [["imageEdit.failed", { description: "imageEdit.noResult" }]]]);
});
