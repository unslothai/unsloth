// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import type { AttachmentAdapter, PendingAttachment } from "@assistant-ui/react";
import ts from "./helpers/typescript.mjs";
import * as images from "../src/features/chat/image-normalize.ts";
import { ImageInputUnavailableError } from "../src/features/chat/utils/image-input-support.ts";
import { readSrc } from "./helpers/kit.ts";

// Exercise the shipped adapter without mounting the app or a model.
const runtime = readSrc("features/chat/runtime-provider.tsx");
const adapterCode = ts.transpileModule(
  runtime.slice(runtime.indexOf("function attachmentRunState"), runtime.indexOf("class PreStreamAwareAttachmentAdapter")) +
  runtime.slice(runtime.indexOf("class VisionImageAdapter"), runtime.indexOf("class PDFAttachmentAdapter")),
  { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
).outputText;

const photo = new File(["photo"], "image.jpg", { type: "image/jpeg" });
const dataURL = "data:image/jpeg;base64,cGhvdG8=";

function adapter(overrides: Record<string, unknown> = {}) {
  const errors: string[] = [];
  const toastIds: unknown[] = [];
  const deps = {
    ...images,
    ImageInputUnavailableError,
    useChatRuntimeStore: { getState: () => ({ params: {}, models: [] }) },
    parseExternalModelId: () => null,
    chatModelLoaded: () => false,
    characterModelAnswers: () => false,
    mcpToolOnlyEnabled: async () => false,
    consumeQueuedChatRunSettings: () => null,
    useChatSplitStore: { getState: () => ({ split: null }) },
    isMcpToolOnly: () => false,
    toast: {
      error: (message: string, options?: { id: string }) => {
        errors.push(message);
        toastIds.push(options?.id);
      },
    },
    ...overrides,
  };
  const instance: AttachmentAdapter = new Function(
    ...Object.keys(deps),
    adapterCode + "\nreturn new VisionImageAdapter(() => 'bag');",
  )(...Object.values(deps));
  const add = instance.add({ file: photo });
  assert.ok(Symbol.asyncIterator in add);
  return { instance, add, errors, toastIds };
}

function installReader(t: TestContext) {
  const reads: Reader[] = [];
  class Reader {
    static LOADING = 1;
    readyState = 0;
    result = dataURL;
    onload = () => undefined;
    onerror = () => undefined;
    onabort = () => undefined;
    readAsDataURL() {
      reads.push(this);
      this.readyState = Reader.LOADING;
    }
    abort() {
      this.readyState = 2;
      this.onabort();
    }
  }
  const previous = globalThis.FileReader;
  Object.assign(globalThis, { FileReader: Reader });
  t.after(() => { globalThis.FileReader = previous; });
  return reads;
}

async function nextAttachment(add: AsyncGenerator<PendingAttachment, void>) {
  const step = await add.next();
  assert.ok(!step.done);
  return step.value;
}

test("a queued JPEG uses the bytes read at attach time exactly once", async (t) => {
  const reads = installReader(t);
  const { instance, add } = adapter();
  assert.equal((await nextAttachment(add)).status.type, "running");
  const ready = nextAttachment(add);
  assert.equal(reads.length, 1);
  const [reader] = reads;
  assert.ok(reader);
  reader.readyState = 2;
  reader.onload();
  const attachment = await ready;
  assert.equal(attachment.status.type, "requires-action");
  // A camera file may no longer be readable by the time the previous reply stops.
  const sent = await instance.send(attachment);
  assert.deepEqual(sent.content, [{ type: "image", image: dataURL }]);
  assert.equal(reads.length, 1);
});

test("a parked image uses the sending chat's MCP mapping", async (t) => {
  const reads = installReader(t);
  const { instance, add } = adapter({
    MCP_TOOL_IMAGE_MIMES: ["image/jpeg"],
    consumeQueuedChatRunSettings: (id: string) => id === "bag" ? { mcpEnabledForChat: true } : null,
    mcpToolOnlyEnabled: async (state?: { activeThreadId: string; mcpEnabledForChat: boolean }) =>
      !state || (state.activeThreadId === "bag" && state.mcpEnabledForChat),
    isMcpToolOnly: () => true,
  });
  await nextAttachment(add);
  const ready = nextAttachment(add);
  reads[0].readyState = 2;
  reads[0].onload();
  const sent = await instance.send(await ready);
  assert.equal(sent.content[0]?.type, "image");
});

test("a send racing the read consumes the image without restoring its chip", async (t) => {
  const reads = installReader(t);
  const { instance, add } = adapter();
  const running = await nextAttachment(add);
  const next = add.next();
  const send = instance.send(running);
  const [reader] = reads;
  assert.ok(reader);
  reader.readyState = 2;
  reader.onload();
  assert.equal((await next).done, true);
  assert.deepEqual((await send).content, [{ type: "image", image: dataURL }]);
  assert.equal(reads.length, 1);
});

for (const failure of ["abort", "error", "timeout"]) {
  test(`a camera read that ends in ${failure} fails at attach time and releases the reader`, async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const reads = installReader(t);
    const { add, errors } = adapter();
    await nextAttachment(add);
    const failureReported = assert.rejects(add.next(), /image\.jpg/);
    const [reader] = reads;
    assert.ok(reader);
    if (failure === "abort") {
      reader.abort();
    } else if (failure === "error") {
      reader.readyState = 2;
      reader.onerror();
    } else {
      t.mock.timers.tick(30_000);
    }
    await failureReported;
    assert.equal(reader.readyState, 2);
    assert.equal(errors.length, 1);
  });
}

test("removing a photo during a read suppresses both late success and late failure", async (t) => {
  const reads = installReader(t);
  for (const event of ["onload", "onerror"] as const) {
    const { instance, add, errors } = adapter();
    const running = await nextAttachment(add);
    const next = add.next();
    await instance.remove(running);
    const reader = reads.at(-1);
    assert.ok(reader);
    reader.readyState = 2;
    reader[event]();
    assert.equal((await next).done, true);
    assert.deepEqual(errors, []);
  }
});

for (const phase of ["load", "encode"]) {
  test(`a stalled HEIC ${phase} frees the canvas and blob URL`, async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const original = { Image: globalThis.Image, document: globalThis.document };
    t.after(() => { Object.assign(globalThis, original); });
    const revoke = t.mock.method(URL, "revokeObjectURL");
    const canvas = {
      width: 0,
      height: 0,
      getContext: () => ({ fillRect() {}, drawImage() {} }),
      toBlob() {},
    };
    class Image {
      naturalWidth = 4032;
      naturalHeight = 3024;
      onload = () => {};
      set src(_url: string) { if (phase === "encode") this.onload(); }
      removeAttribute() {}
    }
    Object.assign(globalThis, { Image, document: { createElement: () => canvas } });
    const file = new File(["camera"], "image.heic", { type: "image/heic" });
    const failed = assert.rejects(images.normalizeChatImage(file), /image\.heic.*timed out/);
    await new Promise<void>((resolve) => setImmediate(resolve));
    if (phase === "encode") assert.equal(canvas.width, 4032);
    t.mock.timers.tick(30_000);
    await failed;
    assert.equal(revoke.mock.callCount(), 1);
    assert.equal(canvas.width, 0);
    assert.equal(canvas.height, 0);
  });
}

test("a send after a failed read keeps the message and reports the missing image", async (t) => {
  const reads = installReader(t);
  const { instance, add, errors } = adapter();
  const running = await nextAttachment(add);
  const failed = assert.rejects(add.next());
  const [reader] = reads;
  assert.ok(reader);
  reader.readyState = 2;
  reader.onerror();
  await failed;
  const sent = await instance.send(running);
  assert.equal(sent.status.type, "complete");
  assert.deepEqual(sent.content, []);
  assert.match(errors.at(-1) ?? "", /image\.jpg.*sent without it/);
});

for (const [label, refusal, expected, overrides] of [
  [
    "a model without vision",
    "No vision",
    ImageInputUnavailableError,
    { chatModelLoaded: () => true, getImageInputUnavailableReason: () => "No vision" },
  ],
  [
    "an unreadable MCP server list",
    "No MCP servers",
    new Error("No MCP servers"),
    { mcpToolOnlyEnabled: async () => null, MCP_LOOKUP_FAILED: "No MCP servers" },
  ],
] as const) {
  test(`${label} refuses every image of a batch with one toast`, async () => {
    const { instance, add, errors, toastIds } = adapter(overrides);
    const second = instance.add({ file: photo });
    assert.ok(Symbol.asyncIterator in second);
    await assert.rejects(add.next(), expected);
    await assert.rejects(second.next(), expected);
    assert.deepEqual(errors, [refusal, refusal]);
    assert.ok(toastIds[0]);
    assert.equal(toastIds[0], toastIds[1]);
  });
}

test("a character with its own model takes an image the loaded model would refuse", async (t) => {
  const reads = installReader(t);
  const { add, errors } = adapter({
    chatModelLoaded: () => true,
    characterModelAnswers: () => true,
    getImageInputUnavailableReason: () => "No vision",
  });
  assert.equal((await nextAttachment(add)).status.type, "running");
  const ready = nextAttachment(add);
  const [reader] = reads;
  assert.ok(reader);
  reader.readyState = 2;
  reader.onload();
  assert.equal((await ready).status.type, "requires-action");
  assert.deepEqual(errors, []);
});
