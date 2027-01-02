// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { fetchModelSize } = await import(
  "../src/features/hub/lib/dataset-size.ts"
);

function stubSiblings(sizes: Record<string, number>, pipelineClass?: string): void {
  globalThis.fetch = (async () =>
    new Response(
      JSON.stringify({
        config: { diffusers: { _class_name: pipelineClass } },
        siblings: Object.entries(sizes).map(([rfilename, size]) => ({
          rfilename,
          size,
        })),
      }),
      { status: 200, headers: { "content-type": "application/json" } },
    )) as typeof fetch;
}

test("a diffusers pipeline skips the pickles its safetensors make redundant", async () => {
  stubSiblings({
    "model_index.json": 1,
    "unet/diffusion_pytorch_model.safetensors": 100,
    "unet/diffusion_pytorch_model.bin": 100,
    "v1-5-pruned.safetensors": 50,
    "v1-5-pruned.ckpt": 50,
    "Model-FP8.pt": 30,
  });
  // The root .pt with no safetensors twin is the only copy and stays.
  assert.deepEqual(await fetchModelSize("acme/sd-shaped"), {
    totalBytes: 1 + 100 + 50 + 30,
    weightsBytes: 100 + 50 + 30,
  });
});

test("an adapter safetensors never drops a component's only .bin", async () => {
  stubSiblings({
    "model_index.json": 1,
    "transformer/adapter_model.safetensors": 5,
    "transformer/diffusion_pytorch_model.bin": 200,
    "vae/diffusion_pytorch_model.fp16.safetensors": 10,
    "vae/diffusion_pytorch_model.bin": 20,
  });
  assert.deepEqual(await fetchModelSize("acme/adapter-shaped"), {
    totalBytes: 1 + 5 + 200 + 10 + 20,
    weightsBytes: 5 + 200 + 10 + 20,
  });
});

test("SDXL checkpoint candidates include both Animagine variants and exclude components and shards", async () => {
  stubSiblings({
    "model_index.json": 671,
    "unet/diffusion_pytorch_model.safetensors": 512,
    "model-00001-of-00002.safetensors": 256,
    "animagine-xl-4.0.safetensors": 6938434056,
    "animagine-xl-4.0-opt.safetensors": 6938350040,
  }, "StableDiffusionXLPipeline");
  const info = await fetchModelSize("cagliostrolab/animagine-xl-4.0");
  assert.deepEqual(info?.imageCheckpointCandidates, [
    { filename: "animagine-xl-4.0.safetensors", bytes: 6938434056 },
    { filename: "animagine-xl-4.0-opt.safetensors", bytes: 6938350040 },
  ]);
});

test("a single-file repo offers its .safetensors files, subfolders included, as checkpoints", async () => {
  stubSiblings({
    "README.md": 1,
    "split_files/diffusion_models/flux-2-klein-4b.safetensors": 7751105712,
    "split_files/text_encoders/qwen_3_4b.safetensors": 8044982048,
    "split_files/model-00001-of-00002.safetensors": 5,
  });
  const info = await fetchModelSize("Comfy-Org/Flux-2-Klein-4B");
  assert.deepEqual(info?.imageCheckpointCandidates, [
    { filename: "split_files/diffusion_models/flux-2-klein-4b.safetensors", bytes: 7751105712 },
    { filename: "split_files/text_encoders/qwen_3_4b.safetensors", bytes: 8044982048 },
  ]);
});

test("a pipeline or transformers repo offers no checkpoint files", async () => {
  for (const marker of ["model_index.json", "config.json"]) {
    stubSiblings({ [marker]: 1, "transformer/model.safetensors": 5, "model.safetensors": 5 });
    const info = await fetchModelSize(`acme/${marker}`);
    assert.equal(info?.imageCheckpointCandidates, undefined);
  }
});

function deferredResponse() {
  let resolve!: (response: Response) => void;
  const promise = new Promise<Response>((done) => { resolve = done; });
  return { promise, resolve };
}

test("reopening a model while its canceled metadata lookup settles starts one fresh lookup", async (t) => {
  const repo = "acme/reopened-sdxl";
  const first = new AbortController();
  const canceled = deferredResponse();
  const fresh = deferredResponse();
  const requests = [canceled, fresh];
  const fetch = t.mock.method(globalThis, "fetch", () => {
    const request = requests.shift();
    assert.ok(request, "concurrent readers must share the replacement lookup");
    return request.promise;
  });
  const initial = fetchModelSize(repo, undefined, first.signal);
  first.abort();
  const reopened = fetchModelSize(repo);
  assert.equal(await initial, null);
  // Let the old fetch finish after the replacement has taken ownership of the key.
  canceled.resolve(Response.json({ siblings: [] }));
  await new Promise<void>((resolve) => setImmediate(resolve));
  const secondReader = fetchModelSize(repo);
  fresh.resolve(Response.json({ siblings: [{ rfilename: "weights.safetensors", size: 42 }] }));
  const expected = {
    totalBytes: 42,
    weightsBytes: 42,
    imageCheckpointCandidates: [{ filename: "weights.safetensors", bytes: 42 }],
    revision: undefined,
  };
  assert.deepEqual(await reopened, expected);
  assert.deepEqual(await secondReader, expected);
  assert.equal(fetch.mock.callCount(), 2);
});

test("the picker offers only confirmed checkpoints from a mixed SDXL repo", async (t) => {
  const { confirmedSdxlCheckpoints } = await import("../src/features/hub/lib/sdxl-checkpoints.ts");
  const { installLocalStorageFake } = await import("./helpers/kit.ts");
  installLocalStorageFake();
  const names = ["edition.safetensors", "unet.safetensors", "model.safetensors"];
  const info = {
    revision: "1".repeat(40), totalBytes: null, weightsBytes: null,
    imageCheckpointCandidates: names.map((filename) => ({ filename, bytes: null })),
  };
  const calls: string[] = [];
  const fetch = t.mock.method(globalThis, "fetch", async (input: RequestInfo | URL) => {
    const params = new URL(String(input), "http://localhost").searchParams;
    assert.equal(params.get("revision"), info.revision);
    assert.equal(params.get("repo_id"), "acme/mixed");
    const filename = params.get("filename")!;
    calls.push(filename);
    return Response.json(filename === "model.safetensors" ? "images" : null);
  });
  const read = () => confirmedSdxlCheckpoints("acme/mixed", info, undefined, new AbortController().signal);
  const expected = [{ ...info.imageCheckpointCandidates[2], page: "images" }];
  assert.deepEqual(await read(), expected);
  assert.deepEqual(await read(), expected);
  assert.deepEqual(calls.sort(), [...names].sort());
  assert.equal(fetch.mock.callCount(), 3);
});

test("confirmed SDXL checkpoints survive a reload for offline reopening", async () => {
  const { rememberSdxlCheckpoints, rememberedSdxlCheckpoints } = await import(
    "../src/features/hub/lib/sdxl-checkpoints.ts"
  );
  const { installLocalStorageFake } = await import("./helpers/kit.ts");
  installLocalStorageFake();
  assert.equal(rememberedSdxlCheckpoints("acme/sdxl"), undefined);
  const files = [{ filename: "edition.safetensors", bytes: 7 }];
  rememberSdxlCheckpoints("Acme/SDXL", files);
  assert.deepEqual(rememberedSdxlCheckpoints("acme/sdxl"), files);
  for (let i = 0; i < 60; i++) rememberSdxlCheckpoints(`acme/r${i}`, files);
  assert.equal(rememberedSdxlCheckpoints("acme/sdxl"), undefined);
  assert.deepEqual(rememberedSdxlCheckpoints("acme/r59"), files);
  const nested = [{ filename: "split_files/diffusion_models/flux-2-klein-4b.safetensors", bytes: 7 }];
  rememberSdxlCheckpoints("Comfy-Org/Flux-2-Klein-4B", nested);
  assert.deepEqual(rememberedSdxlCheckpoints("comfy-org/flux-2-klein-4b"), nested);
  window.localStorage.setItem("unsloth.hub.sdxlCheckpoints", JSON.stringify({ "acme/x": [{ filename: "../a.safetensors" }, { filename: "a/../../b.safetensors" }] }));
  assert.deepEqual(rememberedSdxlCheckpoints("acme/x"), []);
});

test("an untagged repository reads the headers of its model files only, and no more than 40", async (t) => {
  const { confirmedSdxlCheckpoints, headersToRead } = await import("../src/features/hub/lib/sdxl-checkpoints.ts");
  const { installLocalStorageFake } = await import("./helpers/kit.ts");
  installLocalStorageFake();
  const listed = (files: [string, number | null][]) => ({
    totalBytes: null, weightsBytes: null,
    imageCheckpointCandidates: files.map(([filename, bytes]) => ({ filename, bytes })),
  });
  const info = listed([
    ["split_files/diffusion_models/z_image_turbo_bf16.safetensors", 12e9],
    ["split_files/diffusion_models/unknown_size.safetensors", null],
    ["split_files/text_encoders/qwen_3_4b.safetensors", 8e9],
    ["split_files/vae/ae.safetensors", 2e9],
    ["split_files/loras/distill_patch_lora.safetensors", 2e9],
    ["small.safetensors", 3e8],
  ]);
  const calls: string[] = [];
  t.mock.method(globalThis, "fetch", async (input: RequestInfo | URL) => {
    calls.push(new URL(String(input), "http://localhost").searchParams.get("filename")!);
    return Response.json(calls.at(-1)!.includes("z_image") ? "images" : null);
  });
  const found = await confirmedSdxlCheckpoints("acme/packed", info, undefined, new AbortController().signal, true);
  assert.deepEqual(calls, info.imageCheckpointCandidates.slice(0, 2).map((file) => file.filename));
  assert.deepEqual(found, [{ ...info.imageCheckpointCandidates[0], page: "images" }]);

  const many = listed([
    ...Array.from({ length: 60 }, (_, i): [string, number] => [`Other/part_${i}.safetensors`, 5e9]),
    ["base.safetensors", 5e9],
    ["diffusion_models/last.safetensors", 5e9],
  ]);
  assert.equal(headersToRead(many, true).length, 40);
  assert.deepEqual(headersToRead(many, true).slice(0, 2).map((file) => file.filename), ["diffusion_models/last.safetensors", "base.safetensors"]);
  assert.equal(headersToRead(many, false).length, 62);
  calls.length = 0;
  assert.deepEqual(
    await confirmedSdxlCheckpoints("acme/other", many, undefined, new AbortController().signal, true), [],
  );
  assert.equal(calls.length, 12);
  assert.deepEqual(
    await confirmedSdxlCheckpoints("acme/other", many, undefined, new AbortController().signal, true), [],
  );
  assert.equal(calls.length, 12);

  const wan = listed([
    ...Array.from({ length: 20 }, (_, i): [string, number] => [`split_files/diffusion_models/wan2.1_i2v_${i}.safetensors`, 5e9]),
    ["split_files/diffusion_models/wan2.1_t2v_14B.safetensors", 5e9],
    ["TI2V/Wan2_2-TI2V-5B.safetensors", 5e9],
  ]);
  assert.deepEqual(headersToRead(wan, true).slice(0, 2).map((file) => file.filename),
    ["split_files/diffusion_models/wan2.1_t2v_14B.safetensors", "TI2V/Wan2_2-TI2V-5B.safetensors"]);

  const mixed = listed(["a_video", "b_image", "c_video"].map((n): [string, number] => [`${n}.safetensors`, 5e9]));
  t.mock.method(globalThis, "fetch", async (input: RequestInfo | URL) =>
    Response.json(String(input).includes("video.safetensors") ? "video" : "images"));
  const pick = async (untagged: boolean, wanted?: "images" | "video") =>
    (await confirmedSdxlCheckpoints("acme/mixed-pages", mixed, undefined, new AbortController().signal, untagged, wanted))
      .map((file) => file.filename[0]).join("");
  assert.deepEqual([await pick(true), await pick(true, "video"), await pick(false, "images")], ["ac", "ac", "b"]);
});

test("partial abort or Hub errors never exceed 12 untagged misses and stay retryable", async (t) => {
  const { confirmedCheckComplete, confirmedSdxlCheckpoints } = await import("../src/features/hub/lib/sdxl-checkpoints.ts");
  const many = {
    totalBytes: null,
    weightsBytes: null,
    imageCheckpointCandidates: Array.from({ length: 20 }, (_, i) => ({
      filename: `part_${i}.safetensors`,
      bytes: 5e9,
    })),
  };
  let seen = 0;
  const firstAbort = new AbortController();
  t.mock.method(globalThis, "fetch", async () => {
    seen++;
    if (seen === 2) firstAbort.abort();
    if (seen > 2) return new Response(null, { status: 502 });
    return Response.json(null);
  });
  assert.deepEqual(await confirmedSdxlCheckpoints("acme/partial", many, undefined, firstAbort.signal, true), []);
  assert.equal(confirmedCheckComplete(many), false);

  let secondSeen = 0;
  t.mock.method(globalThis, "fetch", async () => {
    secondSeen++;
    return Response.json(null);
  });
  assert.deepEqual(await confirmedSdxlCheckpoints("acme/partial", many, undefined, new AbortController().signal, true), []);
  assert.equal(secondSeen, 10);
  assert.equal(confirmedCheckComplete(many), true);

  const refusing = {
    totalBytes: null,
    weightsBytes: null,
    imageCheckpointCandidates: Array.from({ length: 20 }, (_, i) => ({
      filename: `refused_${i}.safetensors`,
      bytes: 5e9,
    })),
  };
  let refusedCalls = 0;
  t.mock.method(globalThis, "fetch", async () => {
    refusedCalls++;
    return new Response(null, { status: 502 });
  });
  assert.deepEqual(await confirmedSdxlCheckpoints("acme/refused", refusing, undefined, new AbortController().signal, true), []);
  assert.equal(refusedCalls, 12);
  assert.equal(confirmedCheckComplete(refusing), false);
});

test("remembered checkpoints do not survive a changed repository revision", async (t) => {
  const {
    forgetSdxlCheckpoints,
    rememberedSdxlCheckpoints,
    rememberSdxlCheckpoints,
  } = await import("../src/features/hub/lib/sdxl-checkpoints.ts");
  const { installLocalStorageFake } = await import("./helpers/kit.ts");
  installLocalStorageFake();
  const files = [{ filename: "split_files/diffusion_models/model.safetensors", bytes: 4e9 }];
  rememberSdxlCheckpoints("acme/packed", files, "rev-1");
  assert.deepEqual(rememberedSdxlCheckpoints("acme/packed", "rev-1"), files);
  assert.equal(rememberedSdxlCheckpoints("acme/packed", "rev-2"), undefined);
  assert.deepEqual(rememberedSdxlCheckpoints("acme/packed"), files);

  forgetSdxlCheckpoints("acme/packed", "rev-1");
  assert.deepEqual(rememberedSdxlCheckpoints("acme/packed", "rev-1"), files);
  forgetSdxlCheckpoints("acme/packed", "rev-2");
  assert.equal(rememberedSdxlCheckpoints("acme/packed"), undefined);

  window.localStorage.setItem("unsloth.hub.sdxlCheckpoints", JSON.stringify({ "acme/legacy": files }));
  assert.deepEqual(rememberedSdxlCheckpoints("acme/legacy"), files);
  assert.equal(rememberedSdxlCheckpoints("acme/legacy", "rev-1"), undefined);

  let rev = "rev-1";
  let hasConfig = false;
  const fetchMock = t.mock.method(globalThis, "fetch", async () =>
    Response.json({
      sha: rev,
      siblings: hasConfig
        ? [{ rfilename: "config.json", size: 10 }]
        : [{ rfilename: "model.safetensors", size: 4e9 }],
    }),
  );
  const first = await fetchModelSize("acme/rev-check");
  assert.equal(first?.revision, "rev-1");
  assert.equal(first?.imageCheckpointCandidates?.length, 1);
  assert.equal(fetchMock.mock.callCount(), 1);
  rev = "rev-2";
  hasConfig = true;
  const second = await fetchModelSize("acme/rev-check", undefined, undefined, "rev-2");
  assert.equal(second?.revision, "rev-2");
  assert.equal(second?.imageCheckpointCandidates, undefined);
  assert.equal(fetchMock.mock.callCount(), 2);

  const broken = {
    getItem: () => null,
    setItem: () => { throw new Error("quota"); },
    removeItem: () => {},
    clear: () => {},
    key: () => null,
    length: 0,
  };
  Object.defineProperty(window, "localStorage", { value: broken, configurable: true });
  rememberSdxlCheckpoints("acme/quota", files, "rev-q");
  assert.deepEqual(rememberedSdxlCheckpoints("acme/quota", "rev-q"), files);
  assert.equal(rememberedSdxlCheckpoints("acme/quota", "rev-other"), undefined);
});
