// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ViewerEditDraft } from "../src/components/media-viewer-place.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

async function editLibraryImageWith({ fail = false, epochAfterRead = 0, id = "", video = false, viewer = "", draft = undefined as ViewerEditDraft | undefined, onFit = undefined as (() => void) | undefined } = {}) {
  const drafts: unknown[] = [];
  let closed = false;
  const started: unknown[] = [];
  const offered: string[] = [];
  const linked: (string | undefined)[] = [];
  const navigations: unknown[] = [];
  const errors: unknown[] = [];
  let epoch = 0;
  type Open = (navigate: (to: unknown) => Promise<void>, item: unknown, tool?: string, draft?: ViewerEditDraft) => Promise<void>;
  const actions = loadWithStubs<{ editLibraryImage: Open; editImage: (navigate: Parameters<Open>[0], read: () => Promise<Blob>, draft?: ViewerEditDraft, options?: { close: () => void }) => Promise<void>; makeVideoFromLibraryImage: Open }>(new URL("../src/features/library/actions.ts", import.meta.url), {
    fflate: {},
    "@/config/env": {},
    "@/features/audio/audio-page-policy": {},
    "@/features/audio/workflows": {},
    "@/features/auth": { getAuthSessionEpoch: () => epoch },
    "@/features/chat": {},
    "@/features/model-picker": {},
    "@/i18n": { translate: (key: string) => key },
    "@/lib/audio-utils": {},
    "@/lib/api-base": { isTauri: false },
    "@/lib/image-fit": {
      MAX_UPLOAD_IMAGE_SIDE: 4096,
      blobToDataUrl: async () => "data:image/png;base64,AAAA",
      fitImageDataUrl: async (dataUrl: string) => {
        onFit?.();
        return `${dataUrl}#fit`;
      },
    },
    "@/lib/native-files": {},
    "@/lib/toast": { toast: { error: (title: unknown) => errors.push(title) } },
    "@/lib/video-utils": {},
    "@/stores/image-edit-handoff": {
      useImageEditHandoffStore: { getState: () => ({ offer: (url: string, { galleryId, ...draft }: { galleryId?: string }) => {
        offered.push(url);
        linked.push(galleryId);
        drafts.push(draft);
      } }) },
    },
    "@/stores/video-start-handoff": {
      useVideoStartHandoffStore: { getState: () => ({ offer: (start: unknown) => started.push(start) }) },
    },
    "./api": {
      LibraryFileTooLarge: class extends Error {},
      errorMessage: (error: unknown) => String(error),
      libraryItemFile: async () => {
        if (fail) throw new Error("gone");
        epoch = epochAfterRead;
        return new Blob(["x"], { type: "image/png" });
      },
    },
    "./file-kind": {},
    "./file-name": {},
    "./start-chat": {},
  });
  const navigate = async (to: unknown) => void navigations.push(to);
  if (viewer === "chat") {
    await actions.editImage(navigate, async () => new Blob(["source"]), draft, { close: () => { closed = true; } });
  } else if (viewer === "library") {
    await actions.editLibraryImage(navigate, { id, name: "cat.png" }, "reference", draft);
  } else {
    const open = video ? actions.makeVideoFromLibraryImage : actions.editLibraryImage;
    await open(navigate, { id, name: "cat.png" });
  }
  return { offered, linked, navigations, errors, started, drafts, closed };
}

test("a viewer sends the ordered reference list even when the new edit has none", async () => {
  const draft = { prompt: "Mix", references: ["blue", "yellow"], current: () => true };
  const chat = await editLibraryImageWith({ viewer: "chat", draft });
  assert.deepEqual(chat.drafts, [{ tool: undefined, prompt: "Mix", references: ["blue", "yellow"], viewerEdit: undefined }]);
  const library = await editLibraryImageWith({ viewer: "library", draft: { ...draft, references: [] } });
  assert.deepEqual(library.drafts, [{ tool: "reference", prompt: "Mix", references: [], viewerEdit: undefined }]);
});

test("viewer marks travel beside the original, its gallery link and ordered references", async () => {
  const notes = { marked: "left", instruction: "At pin 1: Blue", title: "Blue" };
  for (const viewer of ["chat", "library"]) {
    const draft = {
      prompt: "", references: ["first", "second"], current: () => true,
      prepare: async (blob: Blob) => {
        assert.equal(await blob.text(), viewer === "chat" ? "source" : "x");
        return notes;
      },
    };
    const result = await editLibraryImageWith({ viewer, id: "image:abc", draft });
    assert.deepEqual(result.offered, ["data:image/png;base64,AAAA#fit"]);
    assert.deepEqual(result.linked, [viewer === "library" ? "abc" : undefined]);
    assert.deepEqual(result.drafts, [{
      tool: viewer === "library" ? "reference" : undefined, prompt: "", references: draft.references, viewerEdit: notes,
    }]);
    assert.equal(result.closed, viewer === "chat");
  }
});

test("a failed or stale marked copy leaves the viewer open and starts no edit", async () => {
  for (const fail of [true, false]) {
    let current = true;
    const draft = {
      prompt: "Here", current: () => current,
      prepare: async () => {
        if (fail) throw new Error("could not encode");
        current = false;
        return { marked: "late", instruction: "Here", title: "Here" };
      },
    };
    const result = await editLibraryImageWith({ viewer: "chat", draft });
    assert.deepEqual(result.offered, []);
    assert.deepEqual(result.navigations, []);
    assert.equal(result.closed, false);
    assert.deepEqual(result.errors, fail ? ["library.toast.editImageFailed"] : []);
  }
  let current = true;
  let prepared = false;
  const result = await editLibraryImageWith({
    viewer: "chat",
    onFit: () => { current = false; },
    draft: {
      prompt: "Here", current: () => current,
      prepare: async () => {
        prepared = true;
        return { marked: "late", instruction: "Here", title: "Here" };
      },
    },
  });
  assert.equal(prepared, false);
  assert.deepEqual(result.offered, []);
  assert.equal(result.closed, false);
});

test("Edit image hands the fitted image to the Images page and opens it", async () => {
  const { offered, navigations, errors } = await editLibraryImageWith();
  assert.deepEqual(offered, ["data:image/png;base64,AAAA#fit"]);
  assert.deepEqual(navigations, [{ to: "/images" }]);
  assert.deepEqual(errors, []);
});

test("Make a video hands the fitted image to the Video page instead", async () => {
  const { offered, started, navigations } = await editLibraryImageWith({ video: true });
  assert.deepEqual(offered, []);
  assert.deepEqual(started, [{ dataUrl: "data:image/png;base64,AAAA#fit" }]);
  assert.deepEqual(navigations, [{ to: "/video" }]);
});

test("Edit image links the edit to a gallery image, not to a chat's own copy", async () => {
  assert.deepEqual((await editLibraryImageWith({ id: "image:abc" })).linked, ["abc"]);
  assert.deepEqual((await editLibraryImageWith({ id: "sandbox:chat/abc.png" })).linked, [undefined]);
});

test("Edit image says so when the file cannot be read, and opens nothing", async () => {
  const { offered, navigations, errors } = await editLibraryImageWith({ fail: true });
  assert.deepEqual(offered, []);
  assert.deepEqual(navigations, []);
  assert.deepEqual(errors, ["library.toast.editImageFailed"]);
});

test("Edit image hands nothing to an account that signed in during the read", async () => {
  const { offered, navigations } = await editLibraryImageWith({ epochAfterRead: 1 });
  assert.deepEqual(offered, []);
  assert.deepEqual(navigations, []);
});

function slowReads() {
  const offered: string[] = [];
  const reads = new Map<string, (blob: Blob) => void>();
  const actions = loadWithStubs<{
    openLibraryImage: (item: { name: string }, use: (url: string) => void, current?: () => boolean) => Promise<void>;
    editLibraryImage: (navigate: (to: unknown) => Promise<void>, item: { name: string }) => Promise<void>;
  }>(new URL("../src/features/library/actions.ts", import.meta.url), {
    fflate: {},
    "@/config/env": {},
    "@/features/audio/audio-page-policy": {},
    "@/features/audio/workflows": {},
    "@/features/auth": { getAuthSessionEpoch: () => 0 },
    "@/features/chat": {},
    "@/features/model-picker": {},
    "@/i18n": { translate: (key: string) => key },
    "@/lib/audio-utils": {},
    "@/lib/api-base": { isTauri: false },
    "@/lib/image-fit": {
      MAX_UPLOAD_IMAGE_SIDE: 4096,
      blobToDataUrl: async (blob: Blob) => `data:${await blob.text()}`,
      fitImageDataUrl: async (dataUrl: string) => dataUrl,
    },
    "@/lib/native-files": {},
    "@/lib/toast": { toast: { error: () => {} } },
    "@/lib/video-utils": {},
    "@/stores/image-edit-handoff": {
      useImageEditHandoffStore: { getState: () => ({ offer: (url: string) => offered.push(url) }) },
    },
    "@/stores/video-start-handoff": {},
    "./api": {
      LibraryFileTooLarge: class extends Error {},
      errorMessage: (error: unknown) => String(error),
      libraryItemFile: (item: { name: string }) =>
        new Promise<Blob>((resolve) => reads.set(item.name, resolve)),
    },
    "./file-kind": {},
    "./file-name": {},
    "./start-chat": {},
  });
  return { offered, reads, ...actions };
}

test("Edit image keeps only the newest click when an earlier read finishes last", async () => {
  const { offered, reads, editLibraryImage } = slowReads();
  const navigate = async () => {};
  const first = editLibraryImage(navigate, { name: "first" });
  const second = editLibraryImage(navigate, { name: "second" });
  reads.get("second")?.(new Blob(["second"]));
  await second;
  reads.get("first")?.(new Blob(["first"]));
  await first;
  assert.deepEqual(offered, ["data:second"]);
});

test("a picture with its own claim is not dropped by the next picture opened", async () => {
  const { offered, reads, openLibraryImage } = slowReads();
  const use = (url: string) => offered.push(url);
  let wanted = true;
  const start = openLibraryImage({ name: "start" }, use, () => true);
  const replaced = openLibraryImage({ name: "replaced" }, use, () => wanted);
  const end = openLibraryImage({ name: "end" }, use, () => true);
  wanted = false;
  for (const name of ["end", "replaced", "start"]) reads.get(name)?.(new Blob([name]));
  await Promise.all([start, replaced, end]);
  assert.deepEqual(offered, ["data:end", "data:start"]);
});
