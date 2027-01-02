// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import { AssistantRuntimeImpl, LocalRuntimeCore } from "@assistant-ui/core/internal";
import * as zustand from "zustand";

import type { ViewerImage, holdMessage, placeEdit, useImageViewerStore } from "../src/components/image-viewer.tsx";
import * as images from "../src/features/chat/image-normalize.ts";
import * as photos from "../src/features/chat/photo-edit.ts";
import { DraftScopedAttachmentAdapter } from "../src/features/chat/draft-attachment-adapter.ts";
import * as drafts from "../src/features/chat/utils/draft-files.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

type Composer = {
  getState: () => { attachments: readonly { id: string; name: string; status: { type: string }; file?: File; mcpToolOnly?: boolean; content?: { image: string }[] }[] };
  subscribe: (changed: () => void) => void;
  addAttachment: (file: File) => Promise<void>;
  getAttachmentByIndex: (index: number) => { remove: () => Promise<void> };
  setText: (text: string) => void;
  send: (options?: object) => void;
  beginEdit: () => void;
  cancel: () => void;
};

const runtime = readSrc("features/chat/runtime-provider.tsx");
const adapterCode = ts.transpileModule(
  runtime.slice(runtime.indexOf("class VisionImageAdapter"), runtime.indexOf("class PDFAttachmentAdapter")),
  { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
).outputText;
const settled = () => new Promise((resolve) => setTimeout(resolve, 5));
const png = (text: string) => new File([text], "photo.png", { type: "image/png" });

function page(t: TestContext, overrides: Record<string, unknown> = {}, captureCurrent?: () => () => boolean) {
  const errors: string[] = [];
  const toast = { error: (said: string) => errors.push(said), success: () => undefined };
  const deps = {
    ...images,
    ...photos,
    ...drafts,
    useChatRuntimeStore: { getState: () => ({ params: {}, models: [] }) },
    parseExternalModelId: () => null,
    chatModelLoaded: () => false,
    characterModelAnswers: () => false,
    mcpToolOnlyEnabled: async () => false,
    isMcpToolOnly: (value: { mcpToolOnly?: boolean }) => value.mcpToolOnly === true,
    MCP_TOOL_IMAGE_MIMES: ["image/png", "image/jpeg"],
    toast,
    translate: (key: string) => key,
    ...overrides,
  };
  const adapter = new Function(...Object.keys(deps), `${adapterCode}\nreturn new VisionImageAdapter();`)(...Object.values(deps));
  const attachments = captureCurrent ? new DraftScopedAttachmentAdapter(adapter, captureCurrent) : adapter;
  const chatModel = { run: async () => ({ content: [] }) };
  const { thread } = new AssistantRuntimeImpl(new LocalRuntimeCore({ adapters: { attachments, chatModel } } as never, undefined) as never);

  const browser = {
    FileReader: class {
      static LOADING = 1;
      readyState = 2;
      result = "";
      onload = () => undefined;
      readAsDataURL = (file: File) =>
        void file.text().then((text) => {
          this.result = `${file.type}:${text}`;
          this.onload();
        });
    },
    Image: class {
      naturalWidth = 40;
      naturalHeight = 30;
      onload = () => {};
      set src(_: string) {
        this.onload();
      }
      removeAttribute() {}
    },
    document: {
      createElement: () => ({
        getContext: () => ({ fillRect() {}, drawImage() {} }),
        toBlob: (done: (blob: Blob) => void, type: string) => done(new Blob(["converted"], { type })),
      }),
    },
  };
  const had = Object.keys(browser).map((name) => [name, (globalThis as Record<string, unknown>)[name]]);
  Object.assign(globalThis, browser);
  t.after(() => Object.assign(globalThis, Object.fromEntries(had)));

  const viewer = loadWithStubs<{ useImageViewerStore: typeof useImageViewerStore; holdMessage: typeof holdMessage; placeEdit: typeof placeEdit }>(new URL("../src/components/image-viewer.tsx", import.meta.url), {
    zustand,
    react: { lazy: () => null },
    "react/jsx-runtime": stubJsxRuntime(),
    "@/features/auth/session-events": {},
    "@/i18n": { translate: (key: string) => key },
    "@/lib/toast": { toast },
  });
  const state = viewer.useImageViewerStore.getState;
  const server = { save: async (picture: Blob): Promise<Blob> => picture };
  const canvas = { encode: async (image: string, type: string): Promise<Blob> => new Blob([image], { type }) };
  const gallery = new Map<string, Blob>();
  let saves = 0;
  const keep = async (text: string, workflow: string) => {
    const id = `g${++saves}`;
    gallery.set(id, await server.save(new Blob([text], { type: "image/png" })));
    return { id, url: id, workflow };
  };
  const jobs = loadWithStubs<{
    keepCopy: (key: string, copy: object, name?: unknown) => Promise<boolean>;
    startEdit: (ask: object) => Promise<boolean>;
    setEditHost: (host: object) => () => void;
    galleryViewerImage: (image: object) => ViewerImage;
  }>(new URL("../src/features/images/edit-bar/edit-job.ts", import.meta.url), {
    zustand,
    "@/components/image-viewer": viewer,
    "@/features/media-catalog/saved-model-settings": { loadSavedModelSettings: async () => {} },
    "@/features/auth": {
      getAuthSessionEpoch: () => 1,
      authFetch: async (_: string, { body }: { body: string }) => keep(JSON.parse(body).image, JSON.parse(body).workflow),
    },
    "@/i18n": { translate: (key: string) => key },
    "@/lib/gallery-flags": { notifyGalleryChanged: () => undefined },
    "@/lib/toast": { toast },
    "../api": {
      parseJson: async (value: unknown) => value,
      fetchGalleryBlob: async (id: string) => gallery.get(id),
      generateDiffusionImage: async () => ({ images: [await keep("redrawn", "edit")] }),
      getGenerateProgress: async () => null,
    },
    "../connection-cancel": {},
    "../connection-run": { followOrder: (result: unknown) => ({ result }) },
    "./edit-download": {},
    "@/lib/diffusion-pipeline-load-target": {},
    "./edit-unfinished": {},
    "./edit-models": { sourceFields: () => ({}) },
  });

  const box = thread.composer as unknown as Composer;
  const open = (composer = box, loadSent?: () => Promise<Blob>) => {
    let now = composer.getState();
    composer.subscribe(() => setTimeout(() => (now = composer.getState())));
    const shown = { getState: () => now, addAttachment: composer.addAttachment.bind(composer) };
    const pictures = now.attachments.map((attachment) => {
      const { id, file, content } = attachment;
      const load = async () => file ?? loadSent?.() ?? new Blob([content![0]!.image.replace("image/png:", "")], { type: "image/png" });
      const photo = photos.composerPhoto(() => shown, id, attachment.name, load, deps.isMcpToolOnly(attachment));
      return { key: `composer:${id}`, title: "", fileName: "", unsent: true, ...photo };
    });
    state().show(pictures);
  };
  const barKey = (at: number) => {
    const { key, galleryId, unsent } = state().images[at]!;
    return unsent ? key : (galleryId ?? key);
  };
  const edit = async (at: number, image: string, workflow = "resize") => {
    const key = barKey(at);
    const onEdited = (made: object, _: boolean, from: string) => state().add(from, jobs.galleryViewerImage(made));
    jobs.setEditHost({ key, onEdited });
    const placed = await viewer.placeEdit(key, { picture: (type) => canvas.encode(image, type), cutout: workflow === "cutout" });
    const done = await jobs.keepCopy(key, { image, workflow, prompt: "" }, placed);
    await settled();
    return done;
  };
  const holds = (composer = box) => Promise.all(composer.getState().attachments.map(({ file, content }) => file?.text() ?? content?.[0]?.image));
  const questions = () => thread.getState().messages.filter(({ role }) => role === "user").map(({ attachments }) => attachments as unknown as { id: string; content: { image: string }[] }[]);
  const sent = (at = 0) => questions()[at]!.map(({ content }) => content[0]!.image);
  const send = async (composer = box, text = "which one?") => {
    composer.setText(text);
    composer.send({ startRun: false });
    await settled();
  };
  const draw = (at: number) =>
    jobs.startEdit({ key: barKey(at), tool: "describe", model: { kind: "connected", source: {} }, request: () => ({}) });
  const editInLibrary = (id: string) => viewer.placeEdit(id, { picture: async () => new Blob(["from the Library"], { type: "image/png" }) });
  const hold = (at: number) => viewer.holdMessage(barKey(at));
  return { box, adapter, open, state, server, canvas, hold, edit, editInLibrary, draw, holds, send, sent, questions, errors, thread };
}

test("a photo edited before it is sent goes out as edited, in its own place, also after a second edit", async (t) => {
  assert.match(readSrc("components/assistant-ui/attachment-preview.tsx"), /\.\.\.composerPhoto\(/);
  const { box, open, state, edit, holds, send, sent, errors } = page(t);
  const [first, second] = [png("first"), png("second")];
  await box.addAttachment(first);
  await box.addAttachment(second);
  await drafts.keepDraftFiles("chat-draft:a", [first, second]);
  open();
  assert.equal(await edit(0, "cropped"), true);
  assert.deepEqual(await holds(), ["cropped", "second"]);
  await edit(1, "cropped and marked");
  assert.deepEqual(await holds(), ["cropped and marked", "second"]);
  assert.deepEqual(await drafts.draftFiles("chat-draft:a"), box.getState().attachments.map(({ file }) => file));
  assert.ok(errors.includes("chatComposer.toast.editedPhotoNotKept"), "there is no browser storage here, and it says so");
  open();
  assert.equal(state().images.length, 2, "the edits are not listed beside the photo they replaced");
  await send();
  assert.deepEqual(sent(), ["image/png:cropped and marked", "image/png:second"]);
});

test("a message waits until the crop is ready, not until it is saved; a model's edit lands after the viewer was closed", async (t) => {
  const { box, open, state, server, canvas, edit, draw, send, sent } = page(t);
  let finish = () => {};
  let encoded = () => {};
  canvas.encode = (image, type) => new Promise((resolve) => (encoded = () => resolve(new Blob([image], { type }))));
  server.save = (picture) => new Promise((resolve) => (finish = () => resolve(picture)));
  await box.addAttachment(png("address"));
  open();
  const crop = edit(0, "cropped");
  await settled();
  state().close();
  assert.equal(box.getState().attachments[0]!.status.type, "running", "this is what holds Send");
  await send();
  encoded();
  await settled();
  assert.deepEqual(sent(), ["image/png:cropped"]);
  finish();
  await crop;

  await box.addAttachment(png("address"));
  open();
  const drawing = draw(0);
  await settled();
  state().close();
  assert.equal(box.getState().attachments[0]!.status.type, "requires-action", "a model can take minutes, so it holds nothing");
  finish();
  await drawing;
  await send();
  assert.deepEqual(sent(1), ["image/png:redrawn"]);
});

test("an edit never lands on a photo that was sent or removed, nor one made in the Library", async (t) => {
  const { box, open, state, canvas, edit, editInLibrary, holds, send, sent, thread } = page(t);
  await box.addAttachment(png("sent"));
  open();
  await send();
  await edit(0, "after the send");
  assert.deepEqual([await holds(), sent()], [[], ["image/png:sent"]]);
  assert.equal(state().images.at(-1)!.unsent, false, "an edit like any other");

  const message = thread.getMessageByIndex(0).composer as unknown as Composer;
  message.beginEdit();
  open(message);
  const { encode } = canvas;
  canvas.encode = async (image, type) => (await settled(), message.cancel(), encode(image, type));
  await edit(0, "after Cancel");
  canvas.encode = encode;
  assert.deepEqual([await holds(message), sent()], [[], ["image/png:sent"]]);

  await box.addAttachment(png("removed"));
  open();
  await box.getAttachmentByIndex(0).remove();
  await settled();
  await edit(0, "too late");
  assert.deepEqual(await holds(), []);

  await box.addAttachment(png("photo"));
  open();
  await edit(0, "crop");
  await editInLibrary("g5");
  assert.deepEqual(await holds(), ["crop"]);
});

test("deleting an edit in the viewer puts back the picture it was made from", async (t) => {
  const { box, open, state, edit, holds } = page(t);
  const remove = async (id: string) => {
    state().drop(`image:${id}`);
    await settled();
    return (await holds())[0];
  };
  await box.addAttachment(png("photo"));
  open();
  await edit(0, "crop");
  await edit(1, "crop and mark");
  assert.equal(await remove("g2"), "crop");
  await edit(0, "other crop");
  assert.equal(await remove("g1"), "other crop", "one that is not in the message changes nothing");
  assert.equal(await remove("g3"), "photo");
});

for (const fails of [false, true]) {
  test(`the original read cannot undo a crop when it ${fails ? "fails" : "finishes"} late`, async (t) => {
    const original = png("original");
    let finish = () => {};
    const { box, open, edit, holds, send, sent, errors } = page(t, {
      readChatImageDataURL: (file: File) => file === original
        ? new Promise((resolve, reject) => (finish = () => fails ? reject(new Error("late read")) : resolve("original")))
        : images.readChatImageDataURL(file),
    });
    const reading = box.addAttachment(original);
    await settled();
    open();
    await edit(0, "crop");
    finish();
    await reading;
    assert.deepEqual(await holds(), ["crop"]);
    await send();
    assert.deepEqual(sent(), ["image/png:crop"]);
    assert.deepEqual(errors, []);
  });
}

for (const done of [true, false]) {
  test(`a ${done ? "cancelled" : "failed"} crop during conversion still sends PNG to tools`, async (t) => {
    let resume = () => {};
    const converting = new Promise<void>((resolve) => (resume = resolve));
    let conversions = 0;
    const { box, open, hold, send, sent } = page(t, {
      mcpToolOnlyEnabled: async () => true,
      normalizeChatImage: async (file: File) => {
        conversions++;
        await converting;
        return images.normalizeChatImage(file);
      },
    });
    const adding = box.addAttachment(new File(["camera"], "photo.avif", { type: "image/avif" }));
    await settled();
    open();
    hold(0)(done);
    await settled();
    resume();
    await adding;
    await settled();
    await send();
    assert.deepEqual(sent(), ["image/png:converted"]);
    assert.equal(conversions, 1);
  });
}

test("reopening during encoding still lets the user undo the crop", async (t) => {
  const { box, open, state, canvas, edit, send, sent } = page(t);
  await box.addAttachment(png("original"));
  open();
  let finish = () => {};
  canvas.encode = (text, type) => new Promise((resolve) => (finish = () => resolve(new Blob([text], { type }))));
  const saving = edit(0, "crop");
  await settled();
  state().close();
  open();
  finish();
  await saving;
  await state().drop("image:g1");
  await send();
  assert.deepEqual(sent(), ["image/png:original"]);
});

test("deleting an older copy cannot undo a newer edit the Library failed to save", async (t) => {
  const { box, open, state, server, edit, send, sent } = page(t);
  await box.addAttachment(png("original"));
  open();
  await edit(0, "crop");
  server.save = async () => { throw new Error("disk full"); };
  assert.equal(await edit(1, "marked"), false);
  await state().drop("image:g1");
  await send();
  assert.deepEqual(sent(), ["image/png:marked"]);
});

test("deleting an older crop that was saved last leaves the newer one in the message", async (t) => {
  const { box, open, state, server, edit, holds } = page(t);
  const saved: (() => void)[] = [];
  server.save = (picture) => new Promise((resolve) => saved.push(() => resolve(picture)));
  await box.addAttachment(png("address"));
  open();
  const older = edit(0, "first crop");
  await settled();
  const newer = edit(0, "second crop");
  await settled();
  saved[1]!();
  await newer;
  saved[0]!();
  await older;
  state().drop("image:g1");
  await settled();
  assert.deepEqual(await holds(), ["second crop"]);
  state().drop("image:g2");
  await settled();
  assert.deepEqual(await holds(), ["address"]);
});

test("changing a sent question sends the edit as a file of its own and leaves the first wording alone", async (t) => {
  const { box, open, state, hold, edit, holds, send, sent, questions, thread } = page(t);
  await box.addAttachment(png("table"));
  await send();
  const message = thread.getMessageByIndex(0).composer as unknown as Composer;
  message.beginEdit();
  open(message);
  await edit(0, "table with a circle");
  assert.deepEqual([await holds(message), sent()], [["table with a circle"], ["image/png:table"]]);
  const before = questions()[0]![0]!.id;
  await send(message);
  assert.deepEqual(sent(), ["image/png:table with a circle"]);
  const cropped = questions()[0]![0]!.id;
  assert.notEqual(cropped, before, "the Library takes one id for one file");

  const again = thread.getMessageByIndex(0).composer as unknown as Composer;
  again.beginEdit();
  open(again);
  hold(0)(true);
  await settled();
  await edit(0, "taken back");
  state().drop("image:g2");
  await settled();
  await send(again, "same photo");
  assert.deepEqual([questions()[0]![0]!.id, sent()], [cropped, ["image/png:table with a circle"]]);
});

test("a slow source read for a hold cannot replace the crop in a sent question", async (t) => {
  const { box, open, hold, edit, send, sent, thread } = page(t);
  await box.addAttachment(png("address"));
  await send();
  const message = thread.getMessageByIndex(0).composer as unknown as Composer;
  message.beginEdit();
  const original = new Blob(["address"], { type: "image/png" });
  let finish = () => {};
  let reads = 0;
  open(message, async () => ++reads === 1 ? new Promise<Blob>((resolve) => (finish = () => resolve(original))) : original);
  const release = hold(0);
  const crop = edit(0, "cropped");
  await settled();
  finish();
  await crop;
  release(true);
  await settled();
  await send(message);
  assert.deepEqual(sent(), ["image/png:cropped"]);
  assert.equal(reads, 1);
});

test("Send waits for the crop without fetching the displayed photo again", async (t) => {
  const { box, open, state, hold, edit, send, sent, thread } = page(t);
  await box.addAttachment(png("address"));
  await send();
  const message = thread.getMessageByIndex(0).composer as unknown as Composer;
  message.beginEdit();
  const source = new Blob(["address"], { type: "image/png" });
  let reads = 0;
  let resume = () => {};
  const slow = new Promise<Blob>((resolve) => (resume = () => resolve(source)));
  open(message, async () => ++reads === 1 ? source : slow);
  await state().images[0]!.load();
  const release = hold(0);
  await settled();
  const parked = message.getState().attachments[0]!.status.type === "running";
  const crop = edit(0, "cropped");
  state().close();
  if (!parked) await send(message);
  resume();
  await crop;
  release(true);
  if (parked) await send(message);
  assert.deepEqual(sent(), ["image/png:cropped"]);
  assert.equal(reads, 1);
});

test("an edited JPEG goes back as JPEG unless its background was cut out, and nothing goes over the limit", async (t) => {
  const { box, open, canvas, edit } = page(t);
  const name = () => `${box.getState().attachments[0]!.name} ${box.getState().attachments[0]!.file!.type}`;
  await box.addAttachment(new File(["photo"], "IMG_1.jpeg", { type: "image/jpeg" }));
  open();
  await edit(0, "marked", "markup");
  assert.equal(name(), "IMG_1.jpg image/jpeg");
  await edit(0, "cut out", "cutout");
  await edit(1, "cut out and marked", "markup");
  assert.equal(name(), "IMG_1.png image/png");
  canvas.encode = async (_, type) => new Blob([new Uint8Array(images.MAX_CHAT_IMAGE_BYTES + 1)], { type });
  await edit(1, "large", "markup");
  assert.equal(name(), "IMG_1.jpg image/jpeg");
  await edit(1, "large again", "markup");
  assert.ok(box.getState().attachments[0]!.file!.size <= images.MAX_CHAT_IMAGE_BYTES, "a JPEG too");
});

test("a photo for MCP tools can be edited, and a crop that can't be saved is still sent", async (t) => {
  const { box, open, server, edit, holds, send, sent, errors } = page(t, { mcpToolOnlyEnabled: async () => true });
  await box.addAttachment(png("photo"));
  open();
  await edit(0, "crop");
  assert.deepEqual([await holds(), errors], [["crop"], []]);
  server.save = async () => Promise.reject(new Error("disk full"));
  assert.equal(await edit(1, "crop and mark"), false);
  assert.deepEqual([await holds(), errors], [["crop and mark"], ["imageEdit.saveFailed"]]);
  await send();
  assert.deepEqual(sent(), ["image/png:crop and mark"]);
});

test("an off-screen tool photo stays small enough to restore", async (t) => {
  const { box, open, canvas, edit, holds } = page(t, { mcpToolOnlyEnabled: async () => true });
  const photo = png("original");
  await box.addAttachment(photo);
  await drafts.keepDraftFiles("chat-draft:tool", [photo]);
  open();
  await box.getAttachmentByIndex(0).remove();
  await settled();
  canvas.encode = async () => new Blob([new Uint8Array(11 * 1024 * 1024)], { type: "image/png" });
  await edit(0, "cutout", "cutout");
  const [stored] = await drafts.draftFiles("chat-draft:tool");
  await box.addAttachment(stored!);
  assert.deepEqual(await holds(), ["converted"]);
});

test("a crop keeps what its photo was attached for, so a changed MCP setting refuses it like the uncropped one", async (t) => {
  for (const forTools of [true, false]) {
    let tools = forTools;
    const { box, adapter, open, state, edit, holds } = page(t, { mcpToolOnlyEnabled: async () => tools });
    const waits = () => box.getState().attachments[0]! as { mcpToolOnly?: boolean };
    await box.addAttachment(png("address"));
    open();
    tools = !forTools;
    await edit(0, "cropped");
    assert.equal(waits().mcpToolOnly === true, forTools);
    await edit(1, "cropped twice");
    await state().drop("image:g2");
    await settled();
    assert.deepEqual([await holds(), waits().mcpToolOnly === true], [["cropped"], forTools]);
    await assert.rejects(adapter.send(waits()), /MCP image settings changed since this image was attached/);
  }
});

test("a crop in a changed question goes out for what the photo was sent for, also after the MCP setting changed", async (t) => {
  for (const forTools of [true, false]) {
    let tools = forTools;
    const { box, open, hold, edit, send, sent, questions, thread } = page(t, { mcpToolOnlyEnabled: async () => tools });
    await box.addAttachment(png("address"));
    await send();
    tools = !forTools;
    for (const step of ["cropped", "cropped twice", "failed"]) {
      const message = thread.getMessageByIndex(0).composer as unknown as Composer;
      message.beginEdit();
      open(message);
      if (step === "failed") hold(0)(false);
      else await edit(0, step);
      await settled();
      await send(message, step);
      const [photo] = questions()[0]! as { content: { mcpToolOnly?: boolean }[]; mcpToolOnly?: boolean }[];
      assert.deepEqual([photo!.mcpToolOnly === true, photo!.content[0]!.mcpToolOnly === true], [forTools, forTools], step);
      assert.deepEqual(sent(), [`image/png:${step === "failed" ? "cropped twice" : step}`]);
    }
  }
});

test("a message sent before a crop that fails goes without the photo, never with the uncropped one", async (t) => {
  const { box, open, state, canvas, edit, send, thread, errors } = page(t);
  await box.addAttachment(png("address"));
  await send();
  const message = thread.getMessageByIndex(0).composer as unknown as Composer;
  message.beginEdit();
  open(message);
  let fail = () => {};
  canvas.encode = () => new Promise((_, reject) => (fail = () => reject(new Error("out of memory"))));
  const crop = assert.rejects(edit(0, "cropped"), /out of memory/);
  await settled();
  state().close();
  await send(message, "changed");
  fail();
  await crop;
  const [photo] = thread.getState().messages[0]!.attachments!;
  assert.deepEqual(photo!.content, []);
  assert.match(errors.join(), /The message was sent without it/);
});

test("of two crops at once the later one stays, whichever is done first", async (t) => {
  const { box, open, canvas, edit, holds, send, sent } = page(t);
  const finish: (() => void)[] = [];
  canvas.encode = (image, type) => new Promise((resolve) => finish.push(() => resolve(new Blob([image], { type }))));
  await box.addAttachment(png("photo"));
  open();
  const first = edit(0, "first crop");
  await settled();
  const second = edit(0, "second crop");
  await settled();
  finish[1]!();
  await second;
  finish[0]!();
  await first;
  assert.deepEqual(await holds(), ["second crop"]);
  await send();
  assert.deepEqual(sent(), ["image/png:second crop"]);
});

test("an older hold that ends after the crop never puts the uncropped photo back, whichever lookup is slow", async (t) => {
  const answers: (() => void)[] = [];
  let slow = false;
  const { box, open, canvas, hold, edit, holds, send, sent } = page(t, {
    mcpToolOnlyEnabled: async () => (slow && (await new Promise<void>((resolve) => answers.push(resolve))), false),
  });
  const finish: (() => void)[] = [];
  canvas.encode = (image, type) => new Promise((resolve) => finish.push(() => resolve(new Blob([image], { type }))));
  await box.addAttachment(png("address"));
  open();
  slow = true;
  const release = hold(0);
  const crop = edit(0, "cropped");
  await settled();
  finish[0]!();
  answers[1]?.();
  await settled();
  answers[0]?.();
  slow = false;
  await settled();
  release(true);
  await crop;
  await settled();
  assert.deepEqual(await holds(), ["cropped"]);
  await send();
  assert.deepEqual(sent(), ["image/png:cropped"]);
});

test("a click or a failed crop after a crop that is still being saved keeps that crop", async (t) => {
  const { box, open, canvas, hold, edit, holds, send, sent } = page(t);
  for (const later of ["nothing to do", "fails"]) {
    let finish = () => {};
    canvas.encode = (image, type) => new Promise((resolve) => (finish = () => resolve(new Blob([image], { type }))));
    await box.addAttachment(png("address"));
    open();
    const crop = edit(0, "cropped");
    await settled();
    open();
    hold(0)(later === "nothing to do");
    await settled();
    assert.equal(box.getState().attachments[0]!.status.type, "running");
    finish();
    await crop;
    assert.deepEqual(await holds(), ["cropped"], later);
    assert.equal("editFailed" in box.getState().attachments[0]!, later === "fails");
    await send();
    assert.deepEqual(sent(later === "fails" ? 1 : 0), ["image/png:cropped"]);
  }
});

test("a click after a crop that then fails does not let the uncropped photo go", async (t) => {
  const { box, open, canvas, hold, edit, holds } = page(t);
  let fail = () => {};
  canvas.encode = () => new Promise((_, reject) => (fail = () => reject(new Error("out of memory"))));
  await box.addAttachment(png("address"));
  open();
  const crop = assert.rejects(edit(0, "cropped"), /out of memory/);
  await settled();
  hold(0)(true);
  await settled();
  fail();
  await crop;
  await settled();
  assert.deepEqual([await holds(), "editFailed" in box.getState().attachments[0]!], [["address"], true]);
});

test("a crop that fails under the hold of its own click ends, and the photo stays unsent", async (t) => {
  const { box, open, canvas, hold, edit, holds } = page(t);
  canvas.encode = async () => Promise.reject(new Error("out of memory"));
  await box.addAttachment(png("address"));
  open();
  const release = hold(0);
  const crop = edit(0, "cropped").then(() => "applied", () => "failed");
  assert.equal(await Promise.race([crop, new Promise((resolve) => setTimeout(resolve, 200, "stuck"))]), "failed");
  assert.equal(box.getState().attachments[0]!.status.type, "running");
  release(false);
  await settled();
  const [photo] = box.getState().attachments;
  assert.deepEqual([await holds(), photo!.status.type, "editFailed" in photo!], [["address"], "requires-action", true]);
});

test("a send while the server is still asked about MCP takes the crop", async (t) => {
  let answer = () => {};
  let asked = Promise.resolve();
  const { box, open, edit, send, sent } = page(t, { mcpToolOnlyEnabled: async () => (await asked, false) });
  await box.addAttachment(png("address"));
  open();
  asked = new Promise((resolve) => (answer = resolve));
  const crop = edit(0, "cropped");
  await send();
  answer();
  await crop;
  await settled();
  assert.deepEqual(sent(), ["image/png:cropped"]);
});

test("an edit that can't be made ready for the message is a failed edit, not a finished one", async (t) => {
  const { box, open, state, canvas, edit, holds } = page(t, { mcpToolOnlyEnabled: async () => true });
  await box.addAttachment(new File(["photo"], "photo.jpg", { type: "image/jpeg" }));
  open();
  const { document } = globalThis;
  const canvasOf = document.createElement;
  const large = async (_: string, type: string) => new Blob([new Uint8Array(10 * 1024 * 1024 + 1)], { type });
  document.createElement = (() => ({ ...canvasOf("canvas"), toBlob: (done: (blob: Blob) => void, type: string) => void large("", type).then(done) })) as never;
  canvas.encode = large;
  await assert.rejects(edit(0, "too large"), /10 MB/);
  canvas.encode = async (_, type) => new Blob([], { type });
  await assert.rejects(edit(0, "unreadable"), /Could not read/);
  await settled();
  assert.deepEqual([await holds(), "editFailed" in box.getState().attachments[0]!, state().images.length], [["photo"], true, 1]);
});

test("a crop that ends after its chat was left and opened again is in the message", async (t) => {
  const { box, holds, send, sent } = page(t, { mcpToolOnlyEnabled: async () => true });
  const photo = png("address");
  await box.addAttachment(photo);
  const { id } = box.getState().attachments[0]!;
  await drafts.keepDraftFiles("chat-draft:back", [photo]);
  await box.getAttachmentByIndex(0).remove();
  let finish = () => {};
  const crop = photos.replacePhoto(() => box, id, async () => photo, {
    picture: (type) => new Promise((resolve) => (finish = () => resolve(new Blob(["cropped"], { type })))),
  });
  await settled();
  const back = box.addAttachment((await drafts.draftFiles("chat-draft:back"))[0]!);
  await settled();
  assert.equal(box.getState().attachments[0]!.status.type, "running");
  finish();
  assert.equal(await crop, true);
  await back;
  assert.deepEqual([await holds(), await Promise.all((await drafts.draftFiles("chat-draft:back")).map((file) => file.text()))], [["cropped"], ["cropped"]]);
  assert.ok("mcpToolOnly" in box.getState().attachments[0]!, "asked anew, like any photo of a chat that is opened again");
  await send();
  assert.deepEqual(sent(), ["image/png:cropped"]);
});

for (const early of [false, true]) {
  test(`a crop finishing ${early ? "before" : "after"} the restore lookup replaces the original`, async (t) => {
    let resume = () => {};
    let lookup = Promise.resolve();
    const { box, open, canvas, edit, send, sent } = page(t, { mcpToolOnlyEnabled: async () => (await lookup, false) });
    const photo = png("address");
    await box.addAttachment(photo);
    await drafts.keepDraftFiles("chat-draft:restoring", [photo]);
    open();
    await box.getAttachmentByIndex(0).remove();
    await settled();
    lookup = new Promise((resolve) => (resume = resolve));
    const restored = box.addAttachment(photo);
    await settled();
    let finish = () => {};
    canvas.encode = (image, type) => new Promise((resolve) => (finish = () => resolve(new Blob([image], { type }))));
    const crop = edit(0, "cropped");
    await settled();
    if (!early) resume();
    await settled();
    const status = box.getState().attachments[0]?.status.type;
    finish();
    await crop;
    resume();
    await restored;
    await send();
    assert.deepEqual(sent(), ["image/png:cropped"]);
    if (!early) assert.equal(status, "running");
  });
}

test("a crop goes on in an unsent chat that was left and opened again, though the first try is cleaned up after that", async (t) => {
  let visit = 1;
  const { box, open, canvas, edit, holds, send, sent } = page(t, {}, () => {
    const at = visit;
    return () => at === visit;
  });
  let finish = () => {};
  canvas.encode = (image, type) => new Promise((resolve) => (finish = () => resolve(new Blob([image], { type }))));
  const photo = png("address");
  await box.addAttachment(photo);
  await drafts.keepDraftFiles("chat-draft:unsent", [photo]);
  open();
  const crop = edit(0, "cropped");
  await settled();
  visit += 1;
  await box.getAttachmentByIndex(0).remove();
  const back = box.addAttachment((await drafts.draftFiles("chat-draft:unsent"))[0]!);
  await settled();
  finish();
  await Promise.all([crop, back]);
  await settled();
  assert.deepEqual([await holds(), box.getState().attachments.map(({ status }) => status.type)], [["cropped"], ["requires-action"]]);
  await send();
  assert.deepEqual(sent(), ["image/png:cropped"]);
});

test("an edit that fails is marked at once, also while an older one is still being made", async (t) => {
  const { box, open, canvas, edit, holds } = page(t);
  const ends: { go: () => void; fail: () => void }[] = [];
  canvas.encode = (image, type) =>
    new Promise((resolve, reject) => ends.push({ go: () => resolve(new Blob([image], { type })), fail: () => reject(new Error("out of memory")) }));
  await box.addAttachment(png("address"));
  open();
  const first = edit(0, "first crop");
  await settled();
  const second = assert.rejects(edit(0, "second crop"), /out of memory/);
  await settled();
  ends[1]!.fail();
  await second;
  const mark = () => [box.getState().attachments[0]!.status.type, "editFailed" in box.getState().attachments[0]!];
  assert.deepEqual(mark(), ["running", true]);
  ends[0]!.go();
  await first;
  await settled();
  assert.deepEqual([await holds(), ...mark()], [["first crop"], "requires-action", true]);
  assert.match(readSrc("features/images/edit-bar/image-edit-bar.tsx"), /imageEdit\.failed"\), \{[^}]*duration: 20_000/, "still there when the older one is done");
});

test("an undo that can't load the earlier picture is refused, and the edit stays in the viewer as in the message", async (t) => {
  const { box, open, state, edit, holds } = page(t);
  await box.addAttachment(png("photo"));
  open();
  await edit(0, "crop");
  await edit(1, "crop and mark");
  state().images[1]!.load = async () => Promise.reject(new Error("disk error"));
  await assert.rejects(state().drop("image:g2"), /disk error/);
  assert.deepEqual([await holds(), state().images.map(({ key }) => key).slice(1)], [["crop and mark"], ["image:g1", "image:g2"]]);
  assert.match(readSrc("components/image-viewer-dialog.tsx"), /await drop\(gone\.key\);\s+await gone\.remove\?\.run\(\);\s+\} catch \(error\) \{\s+toast\.error\(/);
});

test("a crop that ends after its chat was left waits in the draft of that chat, unless the photo was removed", async (t) => {
  const { box, open, canvas, edit } = page(t);
  const kept = async () => Promise.all((await drafts.draftFiles("chat-draft:away")).map((file) => file.text()));
  let finish = () => {};
  canvas.encode = (image, type) => new Promise((resolve) => (finish = () => resolve(new Blob([image], { type }))));
  for (const removed of [false, true]) {
    const photo = png("address");
    await box.addAttachment(photo);
    await drafts.keepDraftFiles("chat-draft:away", [photo]);
    open();
    const crop = edit(0, "cropped");
    await settled();
    await box.getAttachmentByIndex(0).remove();
    await settled();
    if (removed) await drafts.keepDraftFiles("chat-draft:away", []);
    finish();
    await crop;
    assert.deepEqual([await kept(), box.getState().attachments.length], [removed ? [] : ["cropped"], 0]);
  }
});

test("a message is held from the click on, before there is anything to save", async (t) => {
  let answer = () => {};
  let asked = Promise.resolve();
  const { box, open, hold, edit, holds } = page(t, { mcpToolOnlyEnabled: async () => (await asked, false) });
  const photo = () => box.getState().attachments[0]!;
  await box.addAttachment(png("photo"));
  open();
  asked = new Promise((resolve) => (answer = resolve));
  const nothingToDo = hold(0);
  await settled();
  assert.equal(photo().status.type, "running", "also before the server says whether MCP takes the photo");
  answer();
  nothingToDo(true);
  await settled();
  assert.deepEqual([photo().status.type, "editFailed" in photo()], ["requires-action", false]);
  const unreadable = hold(0);
  unreadable(false);
  await settled();
  assert.deepEqual([photo().status.type, "editFailed" in photo(), await holds()], ["requires-action", true, ["photo"]]);
  const release = hold(0);
  await edit(0, "crop");
  release(true);
  await settled();
  assert.deepEqual([photo().status.type, await holds()], ["requires-action", ["crop"]]);
});

test("a model's edit finds the photo after another chat was opened, also when its own is open again", async (t) => {
  const { box, holds } = page(t);
  const photo = png("photo");
  await box.addAttachment(photo);
  const { id } = box.getState().attachments[0]!;
  await drafts.keepDraftFiles("chat-draft:left", [photo]);
  let here: Pick<Composer, "getState" | "addAttachment"> = { getState: () => ({ attachments: [] }), addAttachment: async () => assert.fail("another chat") };
  const edit = (text: string) => photos.replacePhoto(() => here, id, async () => photo, { picture: async (type) => new Blob([text], { type }) });
  const kept = async () => Promise.all((await drafts.draftFiles("chat-draft:left")).map((file) => file.text()));

  assert.equal(await edit("without the address"), true);
  assert.deepEqual(await kept(), ["without the address"]);

  await box.getAttachmentByIndex(0).remove();
  await box.addAttachment((await drafts.draftFiles("chat-draft:left"))[0]!);
  here = box;
  assert.equal(await edit("and blue"), true);
  assert.deepEqual([await holds(), await kept()], [["and blue"], ["and blue"]]);

  await box.getAttachmentByIndex(0).remove();
  await drafts.keepDraftFiles("queued:one", await drafts.draftFiles("chat-draft:left"));
  await drafts.keepDraftFiles("chat-draft:left", []);
  assert.equal(await edit("too late"), false, "sent or removed");
  assert.deepEqual(await holds(), []);
});

test("an edit begun while the chat was closed goes in once it is open again, and holds the message until then", async (t) => {
  const { box, adapter, holds } = page(t, { mcpToolOnlyEnabled: async () => true });
  const photo = png("photo");
  await box.addAttachment(photo);
  await drafts.keepDraftFiles("chat-draft:again", [photo]);
  const waits = () => box.getState().attachments[0]! as ReturnType<Composer["getState"]>["attachments"][number] & { mcpToolOnly?: boolean };
  const { id } = waits();
  const kept = async () => Promise.all((await drafts.draftFiles("chat-draft:again")).map((file) => file.text()));
  const closed: Pick<Composer, "getState" | "addAttachment"> = { getState: () => ({ attachments: [] }), addAttachment: async () => assert.fail("another chat") };
  let here = closed;
  let end = { go: () => {}, fail: () => {} };
  const edit = (text: string) => {
    here = closed;
    return photos.replacePhoto(() => here, id, async () => photo, {
      picture: (type) => new Promise((resolve, reject) => (end = { go: () => resolve(new Blob([text], { type })), fail: () => reject(new Error("out of memory")) })),
    });
  };
  const openAgain = async () => {
    await settled();
    here = box;
    void photos.catchUpPhoto(() => box, waits());
    await settled();
    assert.equal(waits().status.type, "running", "this is what holds Send");
  };

  const first = edit("first");
  await settled();
  end.go();
  assert.equal(await first, true);
  assert.deepEqual([await holds(), await kept()], [["photo"], ["first"]]);
  for (const text of ["second", "third"]) {
    const later = edit(text);
    await openAgain();
    end.go();
    assert.equal(await later, true);
    await settled();
    assert.deepEqual([await holds(), await kept(), waits().status.type, waits().mcpToolOnly], [[text], [text], "requires-action", true]);
  }
  const failing = assert.rejects(edit("never"), /out of memory/);
  await openAgain();
  end.fail();
  await failing;
  await settled();
  assert.deepEqual([await holds(), await kept(), "editFailed" in waits()], [["third"], ["third"], true]);
  assert.equal((await adapter.send(waits())).content[0].image, "image/png:third");
});
