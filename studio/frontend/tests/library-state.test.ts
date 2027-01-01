// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import assert from "node:assert/strict";
import test from "node:test";
import type * as NativeFilesModule from "../src/lib/native-files.ts";
import type { LibraryExample } from "../src/features/library/api.ts";
import * as fflate from "fflate";
import * as zustand from "zustand";
import * as zustandMiddleware from "zustand/middleware";
import { keepUnchanged } from "../src/lib/keep-unchanged.ts";
import { readLimitedBlob } from "../src/lib/read-limited-blob.ts";
import { settleEach, takeTurns } from "../src/lib/settle-each.ts";

import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { fireWindowEvent } = installLocalStorageFake();
const SIGNED_OUT = "unsloth:auth-session-cleared";
const { uniqueFileNames } = await import("../src/features/library/file-name.ts");
const { attachLibraryChatFiles, useLibraryChatHandoffStore } = await import(
  "../src/features/library/chat-handoff-store.ts"
);

const file = (name: string) => new File(["x"], name);
const names = (files: File[] | undefined) => files?.map((f) => f.name);

test("files the composer refuses wait for a model instead of being lost", async () => {
  const handoff = useLibraryChatHandoffStore.getState();
  handoff.offer("single:1", { files: [file("a.png"), file("notes.md")] });
  const added: string[] = [];
  let modelLoaded = false;
  const add = async (f: File) => {
    if (f.name.endsWith(".png") && !modelLoaded) throw new Error("Load a model first");
    added.push(f.name);
  };
  assert.equal(await attachLibraryChatFiles("single:2", add), 0);
  assert.equal(await attachLibraryChatFiles("single:1", add), 1);
  assert.deepEqual(added, ["notes.md"]);
  assert.deepEqual(names(useLibraryChatHandoffStore.getState().held?.files), ["a.png"]);
  assert.equal(await attachLibraryChatFiles("single:2", add, true), 0);
  assert.equal(await attachLibraryChatFiles("single:1", add, true), 1);
  modelLoaded = true;
  assert.equal(await attachLibraryChatFiles("single:1", add, true), 0);
  assert.deepEqual(added, ["notes.md", "a.png"]);
  assert.equal(useLibraryChatHandoffStore.getState().held, null);
});

test("a sign-out drops files handed to a chat that has not taken them", async () => {
  const handoff = useLibraryChatHandoffStore.getState();
  handoff.offer("single:3", { files: [file("a.png")] });
  useLibraryChatHandoffStore.setState({ held: { targetKey: "single:3", files: [file("b.png")] } });
  fireWindowEvent(SIGNED_OUT, {});
  assert.equal(handoff.take("single:3"), null);
  assert.equal(useLibraryChatHandoffStore.getState().held, null);
});

test("a sign-out mid-handoff stops it, and keeps nothing for the next account", async () => {
  useLibraryChatHandoffStore
    .getState()
    .offer("single:4", { files: [file("a.png"), file("b.png"), file("c.png")] });
  const added: string[] = [];
  const add = async (f: File) => {
    added.push(f.name);
    if (f.name === "a.png") fireWindowEvent(SIGNED_OUT, {});
    throw new Error("Load a model first");
  };
  assert.equal(await attachLibraryChatFiles("single:4", add), 0);
  assert.deepEqual(added, ["a.png"]);
  assert.equal(useLibraryChatHandoffStore.getState().held, null);
});

function loadApi(session: { epoch: number }, authFetch: (url: string, init?: RequestInit) => unknown) {
  return loadWithStubs<{
    uploadLibraryFiles: (batch: object, folderId: string | null) => Promise<string[]>;
    updateLibraryItem: (id: string, patch: { name?: string }) => Promise<void>;
    updateLibraryFolder: (id: string, patch: { name?: string }) => Promise<void>;
    fetchLibraryBlob: (item: object, type: string, maxBytes?: number) => Promise<Blob>;
    LibraryFileTooLarge: new () => Error;
    libraryExampleFile: (example: LibraryExample, budget: number) => Promise<File>;
  }>(new URL("../src/features/library/api.ts", import.meta.url), {
    "@/features/auth": {
      authFetch,
      getAuthSessionEpoch: () => session.epoch,
      getAuthToken: () => null,
    },
    "@/i18n": { translate: (key: string) => key },
    "@/lib/api-base": {},
    "@/lib/format-fastapi-error": {},
    "@/lib/read-limited-blob": { readLimitedBlob },
    "./file-name": {},
    "./note-text": {},
  });
}

test("two quick changes to one folder reach the server in the order they were made", async () => {
  const sent: string[] = [];
  let answerFirst = () => {};
  const { updateLibraryFolder } = loadApi({ epoch: 1 }, (_url, init) => {
    const { name } = JSON.parse(String(init?.body)) as { name: string };
    sent.push(name);
    if (name !== "first") return Promise.resolve(new Response("{}"));
    return new Promise((resolve) => (answerFirst = () => resolve(new Response("{}"))));
  });
  const first = updateLibraryFolder("f1", { name: "first" });
  const second = updateLibraryFolder("f1", { name: "second" });
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.deepEqual(sent, ["first"]);
  answerFirst();
  await Promise.all([first, second]);
  assert.deepEqual(sent, ["first", "second"]);
});

test("a preview stops reading at its cap, whatever size the listing said", async () => {
  const bytes = (n: number) =>
    new ReadableStream({
      start(controller) {
        for (let i = 0; i < n; i++) controller.enqueue(new Uint8Array(4));
        controller.close();
      },
    });
  const answer = { body: (): BodyInit => bytes(1), headers: {} as Record<string, string> };
  const api = loadApi({ epoch: 1 }, async () => new Response(answer.body(), { headers: answer.headers }));
  const item = { name: "grew.png", fileUrl: "/f", sizeBytes: 4 };
  assert.equal((await api.fetchLibraryBlob(item, "image/png", 10)).size, 4);
  answer.body = () => bytes(4);
  await assert.rejects(api.fetchLibraryBlob(item, "image/png", 10), api.LibraryFileTooLarge);
  answer.body = () => "x".repeat(40);
  answer.headers = { "content-length": "40" };
  await assert.rejects(api.fetchLibraryBlob(item, "image/png", 10), api.LibraryFileTooLarge);
});

test("an upload's grants from before a sign-in are not sent under it", async () => {
  const session = { epoch: 1 };
  let requests = 0;
  const { uploadLibraryFiles } = loadApi(session, async () => {
    requests += 1;
    return new Response(JSON.stringify({ ids: ["upload:x"] }));
  });
  const batch = { nativePathLeases: ["lease"], sessionEpoch: session.epoch };
  session.epoch += 1;
  await assert.rejects(uploadLibraryFiles(batch, null), /signedOutBeforeUpload/);
  assert.equal(requests, 0);
  const now = { ...batch, sessionEpoch: session.epoch };
  assert.deepEqual(await uploadLibraryFiles(now, null), ["upload:x"]);
});

test("a batch of more than 1000 files goes as several requests", async () => {
  const perRequest: number[] = [];
  const { uploadLibraryFiles } = loadApi({ epoch: 1 }, async (_url, init) => {
    const files = (init?.body as FormData).getAll("files");
    perRequest.push(files.length);
    return new Response(JSON.stringify({ ids: files.map((_, i) => `upload:${i}`) }));
  });
  const files = Array.from({ length: 2500 }, (_, i) => new File(["x"], `${i}.txt`));
  assert.equal((await uploadLibraryFiles({ files, sessionEpoch: 1 }, null)).length, 2500);
  assert.deepEqual(perRequest, [1000, 1000, 500]);
});

test("a desktop drop of more than 999 files keeps each request under the field limit", async () => {
  const fields: number[] = [];
  const { uploadLibraryFiles } = loadApi({ epoch: 1 }, async (_url, init) => {
    const form = init?.body as FormData;
    fields.push(form.getAll("nativePathLeases").length + form.getAll("folderId").length);
    return new Response(JSON.stringify({ ids: ["upload:x"] }));
  });
  const nativePathLeases = Array.from({ length: 1500 }, (_, i) => `lease${i}`);
  await uploadLibraryFiles({ nativePathLeases, sessionEpoch: 1 }, "folder1");
  assert.deepEqual(fields, [1000, 502]);
});

test("the next account's edit does not wait behind one the account that left never finished", { timeout: 2000 }, async () => {
  const session = { epoch: 1 };
  const sent: string[] = [];
  const { updateLibraryItem } = loadApi(session, (_url, init) => {
    const { name } = JSON.parse(String(init?.body)) as { name: string };
    sent.push(name);
    return name === "A's" ? new Promise(() => {}) : Promise.resolve(new Response("{}"));
  });
  void updateLibraryItem("attachment:m:a", { name: "A's" });
  await new Promise((resolve) => setTimeout(resolve, 0));
  session.epoch += 1;
  await updateLibraryItem("attachment:m:a", { name: "B's" });
  assert.deepEqual(sent, ["A's", "B's"]);
});

type Item = { id: string; name: string; favorite: boolean; folderId: string | null };

const galleryNotices: string[] = [];
const unpinned: string[] = [];

function loadStore(
  api: Record<string, unknown>,
  emitted: unknown[] = [],
  session: { epoch: number } = { epoch: 0 },
  starsUndone: string[] = [],
  prepareChatAttachmentDeletion: (attachmentId: string) => Promise<void> = async () => {},
  unstarred: string[] = [],
  adopted: unknown[] = [],
) {
  return loadWithStubs<{
    useLibraryStore: zustand.UseBoundStore<
      zustand.StoreApi<{
        items: Item[];
        refresh: () => Promise<void>;
        removeItem: (id: string, fingerprint?: string) => Promise<void>;
        patchItem: (id: string, patch: Partial<Item>) => Promise<void>;
        keepBeside: (id: string, from: string) => void;
      }>
    >;
  }>(new URL("../src/features/library/store.ts", import.meta.url), {
    zustand,
    "zustand/middleware": zustandMiddleware,
    "@/features/auth": {
      AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT,
      getAuthSessionEpoch: () => session.epoch,
    },
    "@/features/chat": {
      deleteFineTunedModel: async () => {},
      emitChatAttachmentDeleted: (event: unknown) => emitted.push(event),
      prepareChatAttachmentDeletion,
    },
    "@/features/model-picker": {
      usePinnedModelsStore: {
        getState: () => ({ unpinRepo: (repoId: string) => unpinned.push(repoId) }),
      },
    },
    "@/i18n": { translate: (key: string) => key },
    "@/lib/gallery-flags": { notifyGalleryChanged: (kind: string) => galleryNotices.push(kind) },
    "@/lib/keep-unchanged": { keepUnchanged },
    "@/lib/settle-each": { settleEach, takeTurns },
    "./api": { errorMessage: String, ...api },
    "./audio-playback": { stopLibraryAudio: () => {}, stopLibraryAudioOf: () => {} },
    "./favorites-store": {
      useLibraryFavoritesStore: {
        getState: () => ({
          begin: () => ({}),
          adopt: (_: unknown, ids: unknown) => {
            adopted.push(ids);
            return ids;
          },
          mark: (id: string, favorite: boolean) => {
            if (!favorite) unstarred.push(id);
            return { settle: () => {}, undo: () => starsUndone.push(id) };
          },
        }),
      },
    },
    "@/lib/object-url-cache": { clearCachedObjectUrls: () => {} },
  }).useLibraryStore;
}

const item = (id: string, name = id): Item => ({ id, name, favorite: false, folderId: null });

async function bigLibrary(count: number, session = { epoch: 0 }) {
  const ids = Array.from({ length: count }, (_, i) => `${i % 3 ? "image" : "video"}:${i}`);
  const sent: string[] = [];
  let open = 0;
  let peak = 0;
  const request = async (id: string) => {
    sent.push(id);
    open += 1;
    peak = Math.max(peak, open);
    await new Promise((resolve) => setTimeout(resolve));
    open -= 1;
    return [id];
  };
  const store = loadStore(
    {
      getLibrary: async () => ({ items: ids.map((id) => item(id)), folders: [] }),
      deleteLibraryItem: request,
      updateLibraryItem: request,
    },
    [],
    session,
  );
  await store.getState().refresh();
  galleryNotices.length = 0;
  return { ids, store, sent, peak: () => peak };
}

test("a delete of thousands leaves the screen at once and is sent a few requests at a time", async () => {
  const { ids, store, sent, peak } = await bigLibrary(1500);
  const done = Promise.allSettled(ids.map((id) => store.getState().removeItem(id)));
  assert.equal(store.getState().items.length, 0);
  const results = await done;
  assert.ok(results.every(({ status }) => status === "fulfilled"));
  assert.deepEqual(sent, ids);
  assert.ok(peak() <= 16, `${peak()} at once: a browser drops requests past about a thousand`);
  assert.deepEqual(galleryNotices.sort(), ["images", "videos"]);
});

test("a move of thousands shows at once and is sent a few requests at a time", async () => {
  const { ids, store, sent, peak } = await bigLibrary(300);
  const done = Promise.all(ids.map((id) => store.getState().patchItem(id, { folderId: "trip" })));
  assert.ok(store.getState().items.every(({ folderId }) => folderId === "trip"));
  await done;
  assert.deepEqual(sent, ids);
  assert.ok(peak() <= 16, `${peak()} at once`);
  assert.deepEqual(galleryNotices, []);
});

test("one failed delete of many brings only that file back and still tells the galleries", async () => {
  const kept = "image:1";
  let gone: string[] = [];
  const ids = Array.from({ length: 40 }, (_, i) => `image:${i}`);
  const store = loadStore({
    getLibrary: async () => ({
      items: ids.filter((id) => !gone.includes(id)).map((id) => item(id)),
      folders: [],
    }),
    deleteLibraryItem: async (id: string) => {
      if (id === kept) throw new Error("in use");
      gone = [...gone, id];
      return [id];
    },
  });
  await store.getState().refresh();
  galleryNotices.length = 0;
  const results = await Promise.allSettled(ids.map((id) => store.getState().removeItem(id)));
  assert.deepEqual(
    results.flatMap(({ status }, i) => (status === "rejected" ? [ids[i]] : [])),
    [kept],
  );
  assert.deepEqual(store.getState().items.map(({ id }) => id), [kept]);
  assert.deepEqual(galleryNotices, ["images"]);
});

test("a delete still waiting at sign-out is never sent for the next account", async () => {
  const session = { epoch: 0 };
  const { ids, store, sent } = await bigLibrary(100, session);
  const done = Promise.allSettled(ids.map((id) => store.getState().removeItem(id)));
  await Promise.resolve();
  const before = sent.length;
  assert.ok(before < ids.length);
  session.epoch += 1;
  fireWindowEvent(SIGNED_OUT, {});
  await store.getState().refresh();
  const results = await done;
  assert.equal(sent.length, before);
  assert.equal(results.filter(({ status }) => status === "rejected").length, ids.length - before);
  assert.equal(store.getState().items.length, ids.length);
  assert.deepEqual(galleryNotices, []);
});

test("an edit is filed in the folder of the picture it was made from", async () => {
  const filed: unknown[] = [];
  const store = loadStore({
    getLibrary: async () => ({
      items: [{ ...item("image:a"), folderId: "trip" }, { ...item("upload:b"), folderId: "trip" }, item("image:c"), item("image:1"), item("image:2"), item("image:3")],
      folders: [],
    }),
    updateLibraryItem: async (id: string, patch: object) => filed.push([id, patch]),
  });
  await store.getState().refresh();
  const { keepBeside } = store.getState();
  keepBeside("image:1", "a");
  keepBeside("image:2", "upload:b");
  keepBeside("image:3", "c");
  await new Promise((resolve) => setTimeout(resolve));
  assert.deepEqual(filed, [["image:1", { folderId: "trip" }], ["image:2", { folderId: "trip" }]]);
});

test("a failed edit is undone locally when the refresh meant to undo it fails too", async () => {
  let online = true;
  const store = loadStore({
    getLibrary: async () => {
      if (!online) throw new Error("offline");
      return { items: [item("upload:a"), item("upload:b")], folders: [] };
    },
    deleteLibraryItem: async () => {
      throw new Error("offline");
    },
    updateLibraryItem: async () => {
      throw new Error("offline");
    },
  });
  await store.getState().refresh();
  online = false;
  await assert.rejects(store.getState().removeItem("upload:a"));
  await Promise.all([
    assert.rejects(store.getState().patchItem("upload:b", { name: "one" })),
    assert.rejects(store.getState().patchItem("upload:b", { name: "two" })),
  ]);
  assert.deepEqual(store.getState().items, [item("upload:a"), item("upload:b")]);
});

test("undoing a failed edit keeps what a later edit to the same item saved", async () => {
  let online = true;
  const store = loadStore({
    getLibrary: async () => {
      if (!online) throw new Error("offline");
      return { items: [item("upload:a")], folders: [] };
    },
    updateLibraryItem: async (_id: string, patch: Partial<Item>) => {
      if (patch.name) throw new Error("offline");
    },
  });
  await store.getState().refresh();
  online = false;
  await Promise.allSettled([
    store.getState().patchItem("upload:a", { name: "renamed" }),
    store.getState().patchItem("upload:a", { favorite: true }),
  ]);
  assert.deepEqual(store.getState().items, [{ ...item("upload:a"), favorite: true }]);
});

test("an edit still pending at sign-out does not hold back the next account's Library", async () => {
  const store = loadStore({
    getLibrary: async () => ({ items: [item("upload:b")], folders: [] }),
    updateLibraryItem: () => new Promise(() => {}),
  });
  void store.getState().patchItem("upload:a", { name: "never answered" });
  fireWindowEvent(SIGNED_OUT, {});
  await store.getState().refresh();
  assert.deepEqual(store.getState().items, [item("upload:b")]);
});

test("a star that fails offline is undone where Images and Video read it too", async () => {
  const starsUndone: string[] = [];
  let online = true;
  const store = loadStore(
    {
      getLibrary: async () => {
        if (!online) throw new Error("offline");
        return { items: [item("image:a")], folders: [] };
      },
      updateLibraryItem: async () => {
        throw new Error("offline");
      },
    },
    [],
    { epoch: 0 },
    starsUndone,
  );
  await store.getState().refresh();
  online = false;
  await assert.rejects(store.getState().patchItem("image:a", { favorite: true }));
  assert.deepEqual(starsUndone, ["image:a"]);
  assert.equal(store.getState().items[0]!.favorite, false);
});

test("undoing a mirrored star leaves a newer toggle of it alone", () => {
  const { useLibraryFavoritesStore } = loadWithStubs<{
    useLibraryFavoritesStore: zustand.StoreApi<{
      ids: ReadonlySet<string>;
      mark: (id: string, favorite: boolean) => { settle: () => void; undo: () => void };
    }>;
  }>(new URL("../src/features/library/favorites-store.ts", import.meta.url), {
    react: { useEffect: () => {} },
    zustand,
    "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT },
    "@/i18n": { translate: (key: string) => key },
    "@/lib/settle-each": { settleEach },
    "@/lib/toast": { toast: {} },
    "./api": {},
  });
  const stars = useLibraryFavoritesStore.getState();
  const failed = stars.mark("image:a", true);
  failed.undo();
  assert.equal(useLibraryFavoritesStore.getState().ids.has("image:a"), false);
  const first = stars.mark("image:b", true);
  stars.mark("image:b", false);
  first.undo();
  assert.equal(useLibraryFavoritesStore.getState().ids.has("image:b"), false);
  stars.mark("image:b", true).settle();
  first.undo();
  assert.equal(useLibraryFavoritesStore.getState().ids.has("image:b"), true);
});

test("a sandbox file is deleted as the file it was listed as", async () => {
  const deleted: unknown[] = [];
  let fingerprint = "7:1.5";
  const store = loadStore({
    getLibrary: async () => ({
      items: [{ ...item("sandbox:t:a.png"), fingerprint }],
      folders: [],
    }),
    deleteLibraryItem: async (...args: unknown[]) => {
      deleted.push(args);
      return [];
    },
  });
  await store.getState().refresh();
  const shown = store.getState().items[0] as Item & { fingerprint: string };
  fingerprint = "9:2.5";
  await store.getState().refresh();
  await store.getState().removeItem(shown.id, shown.fingerprint);
  assert.deepEqual(deleted, [["sandbox:t:a.png", "7:1.5"]]);
});

test("deleting a fine-tune also drops its model picker pin", async () => {
  const path = "/exports/run/checkpoint-1";
  const store = loadStore({
    getLibrary: async () => ({
      items: [{ ...item(`model:exported:${path}`), model: { path, origin: "exported", exportType: "merged" } }],
      folders: [],
    }),
  });
  await store.getState().refresh();
  unpinned.length = 0;
  await store.getState().removeItem(`model:exported:${path}`);
  assert.deepEqual(unpinned, [path]);
});

test("deleting a chat attachment tells an open chat to drop every version of it", async () => {
  const emitted: unknown[] = [];
  const store = loadStore(
    {
      getLibrary: async () => ({ items: [item("attachment:m%3A1:content-part-x")], folders: [] }),
      deleteLibraryItem: async (id: string) =>
        id === "upload:a" ? [id] : [id, "attachment:m%3A2:content-part-x"],
    },
    emitted,
  );
  await store.getState().refresh();
  await store.getState().removeItem("attachment:m%3A1:content-part-x");
  await store.getState().removeItem("upload:a");
  assert.deepEqual(emitted, [
    { messageId: "m:1", attachmentId: "content-part-x" },
    { messageId: "m:2", attachmentId: "content-part-x" },
  ]);
});

test("deleting a newer version of a chat file drops the card and star of the oldest", async () => {
  const unstarred: string[] = [];
  const store = loadStore(
    {
      getLibrary: async () => ({
        items: [{ ...item("attachment:q1:a"), favorite: true }, item("attachment:q3:a")],
        folders: [],
      }),
      deleteLibraryItem: async () => ["attachment:q1:a", "attachment:q2:a"],
    },
    [],
    { epoch: 0 },
    [],
    undefined,
    unstarred,
  );
  await store.getState().refresh();
  await store.getState().removeItem("attachment:q2:a");
  assert.deepEqual(store.getState().items.map(({ id }) => id), ["attachment:q3:a"]);
  assert.ok(unstarred.includes("attachment:q1:a"));
});

test("a refresh keeps the star on every version of a chat file", async () => {
  const adopted: unknown[] = [];
  const store = loadStore(
    {
      getLibrary: async () => ({
        items: [
          { ...item("attachment:q1:a"), favorite: true, versions: ["attachment:q2:a"] },
          { ...item("attachment:q1:b"), versions: ["attachment:q2:b"] },
        ],
        folders: [],
      }),
    },
    [],
    { epoch: 0 },
    [],
    undefined,
    [],
    adopted,
  );
  await store.getState().refresh();
  assert.deepEqual(adopted, [new Set(["attachment:q1:a", "attachment:q2:a"])]);
});

test("a chat attachment is not deleted when an open chat could not drop it afterwards", async () => {
  const emitted: unknown[] = [];
  const deleted: string[] = [];
  const prepared: string[] = [];
  let chunkLoads = false;
  const store = loadStore(
    {
      getLibrary: async () => ({
        items: [item("attachment:m%3A1:content-part-sha256-ab")],
        folders: [],
      }),
      deleteLibraryItem: async (id: string) => {
        deleted.push(id);
        return [id];
      },
    },
    emitted,
    { epoch: 0 },
    [],
    async (attachmentId) => {
      prepared.push(attachmentId);
      if (!chunkLoads) throw new Error("Failed to fetch dynamically imported module");
    },
  );
  await store.getState().refresh();
  await assert.rejects(store.getState().removeItem("attachment:m%3A1:content-part-sha256-ab"));
  assert.deepEqual(deleted, []);
  assert.deepEqual(emitted, []);

  chunkLoads = true;
  await store.getState().removeItem("attachment:m%3A1:content-part-sha256-ab");
  await store.getState().removeItem("upload:a");
  assert.deepEqual(prepared, ["content-part-sha256-ab", "content-part-sha256-ab"]);
  assert.deepEqual(deleted, ["attachment:m%3A1:content-part-sha256-ab", "upload:a"]);
  assert.deepEqual(emitted, [{ messageId: "m:1", attachmentId: "content-part-sha256-ab" }]);
});

const cancelledDownload = new Error("Save cancelled");
const cat = { id: "cat", name: "Cat", bytes: 2, src: "data:image/webp,ab" };

function loadActions(
  fflate: object,
  saved: (File | Blob)[],
  fileNames: object,
  session: { epoch: number } = { epoch: 0 },
  fetched: (name: string) => void = () => {},
  options: {
    native?: boolean;
    save?: (file: File | Blob) => Promise<unknown>;
    nativeFiles?: Partial<typeof NativeFilesModule>;
    downloadUrl?: (item: { id: string }) => Promise<string>;
    errors?: unknown[];
    handoff?: (files: File[]) => void;
  } = {},
) {
  const toast = Object.assign(() => {}, { loading: () => 0, dismiss: () => {}, error: (...args: unknown[]) => options.errors?.push(args) });
  return loadWithStubs<{
    chatAboutItems: (
      navigate: () => void,
      items: ({ name: string; sizeBytes: number } | LibraryExample)[],
    ) => Promise<void>;
    downloadLibraryItems: (
      items: { id?: string; name: string; sizeBytes: number | null; textOnly?: boolean }[],
      examples?: LibraryExample[],
      readerFor?: (item: { name: string }) => ((item: { name: string }) => Promise<File>) | undefined,
    ) => Promise<void>;
  }>(new URL("../src/features/library/actions.ts", import.meta.url), {
    fflate,
    "@/config/env": { usePlatformStore: { getState: () => ({ deviceType: "linux" }) } },
    "@/features/audio/audio-page-policy": {},
    "@/features/audio/workflows": {},
    "@/features/auth": { getAuthSessionEpoch: () => session.epoch },
    "@/features/chat": {},
    "@/features/model-picker": {},
    "@/i18n": { translate: (key: string) => key },
    "@/lib/audio-utils": {},
    "@/lib/api-base": { isTauri: options.native ?? false },
    "@/lib/image-fit": {},
    "@/stores/image-edit-handoff": {},
    "@/stores/video-start-handoff": {},
    "@/lib/native-files": {
      downloadFile: options.save ?? (async (f: File | Blob) => saved.push(f)),
      downloadUrl: async (_url: string, name: string) => saved.push(file(name)),
      downloadUrlStreaming: async (_url: string, name: string) => {
        const save = options.save ?? (async (f: File | Blob) => saved.push(f));
        return save(file(name));
      },
      isDownloadCancelled: (error: unknown) => error === cancelledDownload,
      ...options.nativeFiles,
    },
    "@/lib/toast": { toast },
    "@/lib/video-utils": {},
    "./api": {
      ...loadApi(session, () => assert.fail("unexpected API request")),
      errorMessage: String,
      libraryDownloadUrl: options.downloadUrl ?? (async (i: { id: string }) => `/download/${i.id}`),
      libraryItemFile: async (i: { name: string }) => {
        fetched(i.name);
        return file(i.name);
      },
    },
    "./file-kind": { fileKind: () => "image" },
    "./file-name": { hasOwnFile: () => true, libraryFileName: (i: { name: string }) => i.name, ...fileNames },
    "./chat-handoff-store": {},
    "./start-chat": {
      MAX_IMAGE_OR_TEXT_BYTES: 20 * 1024 * 1024,
      startLibraryChat: (_navigate: unknown, { files }: { files: File[] }) => options.handoff?.(files),
    },
  });
}

test("an attachment deleted as another account signs in is not dropped from its chats", async () => {
  const emitted: unknown[] = [];
  const session = { epoch: 1 };
  const store = loadStore(
    {
      getLibrary: async () => ({ items: [item("attachment:m:a")], folders: [] }),
      deleteLibraryItem: async () => {
        session.epoch += 1;
      },
    },
    emitted,
    session,
  );
  await store.getState().refresh();
  await store.getState().removeItem("attachment:m:a");
  assert.deepEqual(emitted, []);
});

test("a browser download with a file of unknown size goes one by one, never as a zip", async () => {
  const saved: File[] = [];
  const zipSync = () => {
    throw new Error("zipped in memory");
  };
  const downloadLibraryItems = loadDownloads({ zipSync }, saved, {
    uniqueFileNames: (n: string[]) => n,
  });
  await downloadLibraryItems([
    { name: "a.txt", sizeBytes: 10 },
    { name: "clip.webm", sizeBytes: null },
  ]);
  assert.deepEqual(names(saved), ["a.txt", "clip.webm"]);
});

test("a download started before a sign-in saves nothing of the next account's", async () => {
  const saved: File[] = [];
  const session = { epoch: 1 };
  const fetched: string[] = [];
  const signInDuring = (name: string) => {
    fetched.push(name);
    if (name === "a.txt") session.epoch += 1;
  };
  const downloadLibraryItems = loadDownloads({}, saved, { uniqueFileNames }, session, signInDuring);
  await downloadLibraryItems([
    { name: "a.txt", sizeBytes: null },
    { name: "b.txt", sizeBytes: null },
  ]);
  assert.deepEqual(names(saved), []);
  assert.deepEqual(fetched, ["a.txt"]);
});

test("a zip whose last file is read as another account signs in is not saved", async () => {
  const saved: Blob[] = [];
  const session = { epoch: 1 };
  const download = loadDownloads(fflate, saved, { uniqueFileNames }, session);
  const read = File.prototype.arrayBuffer;
  File.prototype.arrayBuffer = function (this: File) {
    session.epoch += 1;
    return read.call(this);
  };
  try {
    await download([
      { name: "a.txt", sizeBytes: 1 },
      { name: "b.txt", sizeBytes: 1 },
    ]);
  } finally {
    File.prototype.arrayBuffer = read;
  }
  assert.deepEqual(saved, []);
});

test("a browser bundles examples and uploads together with unique names", async () => {
  const saved: Blob[] = [];
  const download = loadDownloads(fflate, saved, { uniqueFileNames });
  await download([{ name: "cat.webp", sizeBytes: 1 }], [cat, cat]);
  assert.equal(saved.length, 1);
  const archive = fflate.unzipSync(new Uint8Array(await saved[0].arrayBuffer()));
  assert.deepEqual(Object.keys(archive), ["cat.webp", "cat (2).webp", "cat (3).webp"]);
  assert.deepEqual(Object.values(archive).map((value) => new TextDecoder().decode(value)), ["x", "ab", "ab"]);
});

test("examples alone form one zip at the limit and save directly above it", async () => {
  const saved: File[] = [];
  const download = loadDownloads(fflate, saved, { uniqueFileNames });
  const large = { ...cat, id: "large", bytes: 256 * 1024 * 1024 - 2, src: "data:image/webp,x" };
  await download([], [large, cat]);
  assert.equal(saved.length, 1);
  assert.equal(saved.pop()?.type, "application/zip");
  await download([], [large, { ...cat, bytes: 3 }]);
  assert.deepEqual(names(saved), ["large.webp", "cat.webp"]);
});

test("a growing example stops at the remaining ZIP budget", async () => {
  const api = loadApi({ epoch: 0 }, () => assert.fail("unexpected API request"));
  await assert.rejects(api.libraryExampleFile(cat, 1), api.LibraryFileTooLarge);
  assert.equal((await api.libraryExampleFile(cat, 2)).size, 2);
});

test("an example stays a picture when the server does not know its type", async () => {
  const api = loadApi({ epoch: 0 }, () => assert.fail("unexpected API request"));
  const file = await api.libraryExampleFile({ ...cat, src: "data:application/octet-stream,ab" }, 2);
  assert.equal(file.type, "image/webp");
});

test("an example over the combined limit leaves an existing uploads zip intact", async () => {
  const saved: File[] = [];
  const download = loadDownloads(fflate, saved, { uniqueFileNames });
  const item = { name: "a.txt", sizeBytes: 128 * 1024 * 1024 };
  await download([item, item], [cat]);
  assert.equal(saved.length, 2);
  assert.equal(saved[0].type, "application/zip");
  assert.equal(saved[1].name, "cat.webp");
});

test("single, native and over-budget examples keep direct downloads", async () => {
  for (const [native, sizeBytes] of [[false, 0], [true, 1], [false, null], [false, 256 * 1024 * 1024]] as const) {
    const saved: File[] = [];
    const download = loadDownloads(fflate, saved, { uniqueFileNames }, undefined, undefined, { native });
    await download(sizeBytes === 0 ? [] : [{ name: "note.txt", sizeBytes }], [cat]);
    assert.deepEqual(names(saved), sizeBytes === 0 ? ["cat.webp"] : ["note.txt", "cat.webp"]);
  }
});

test("a page's own copies are what is saved, alone, zipped and in the desktop app", async () => {
  const read = async ({ name }: { name: string }) => new File(["stamped"], name);
  const two = [{ name: "a.png", sizeBytes: 1 }, { name: "b.png", sizeBytes: 1 }];
  for (const native of [false, true]) {
    const saved: Blob[] = [];
    const stored: string[] = [];
    const download = loadDownloads(fflate, saved, { uniqueFileNames }, undefined, (name) => stored.push(name), { native });
    await download(two.slice(0, 1), [], () => read);
    assert.equal(await saved[0].text(), "stamped");
    await download(two, [cat], () => read);
    assert.equal(saved.length, 2, "one archive");
    const archive = fflate.unzipSync(new Uint8Array(await saved[1].arrayBuffer()));
    assert.deepEqual(Object.values(archive).map((bytes) => new TextDecoder().decode(bytes)), ["stamped", "stamped", "ab"]);
    assert.deepEqual(stored, []);
  }
});

test("the desktop app streams what a page does not change and stays quiet when its archive is cancelled", async () => {
  const clip = { id: "clip", name: "clip.mp4", sizeBytes: 1 };
  const picture = { id: "a", name: "a.png", sizeBytes: 1 };
  const readerFor = ({ name }: { name: string }) =>
    name.endsWith(".png") ? async () => new File(["stamped"], name) : undefined;
  const saved: File[] = [];
  const read: string[] = [];
  const picked: string[] = [];
  const errors: unknown[] = [];
  const nativeFiles = {
    pickNativeDownloadDirectory: async () => "folder",
    downloadUrlInDirectory: async (_token: string, _url: string, name: string) => void picked.push(name),
    releaseNativeDownloadDirectory: async () => {},
  };
  const download = loadDownloads(fflate, saved, { uniqueFileNames }, undefined, (name) => read.push(name), { native: true, nativeFiles });
  await download([clip], [], readerFor);
  await download([clip, clip], [], readerFor);
  assert.deepEqual([names(saved), picked, read], [["clip.mp4"], ["1-clip.mp4", "2-clip.mp4"], []]);

  const save = async () => {
    throw cancelledDownload;
  };
  await loadDownloads(fflate, saved, { uniqueFileNames }, undefined, undefined, { native: true, save, errors })([picture, picture], [], readerFor);
  assert.deepEqual(errors, []);
});

test("a file named __proto__ is kept in a zipped download", async () => {
  const saved: Blob[] = [];
  const downloadLibraryItems = loadDownloads(fflate, saved, { uniqueFileNames });
  await downloadLibraryItems([
    { name: "__proto__", sizeBytes: 1 },
    { name: "a.txt", sizeBytes: 1 },
  ]);
  const archive = fflate.unzipSync(new Uint8Array(await saved[0]!.arrayBuffer()));
  assert.deepEqual(Object.keys(archive), ["__proto__ (2)", "a.txt"]);
});


function loadNativeDownloads(
  invoke: (command: string, args?: { token?: string; url?: string; fileName?: string }) => Promise<unknown>,
) {
  return loadWithStubs<typeof NativeFilesModule>(new URL("../src/lib/native-files.ts", import.meta.url), {
    "@/lib/api-base": { isTauri: true },
    "@/lib/data-uri": {},
    "@tauri-apps/api/core": { invoke },
  });
}

test("Desktop exports images with numbered names through one directory without fetching their bodies", async () => {
  const saved: { token?: string; url?: string; fileName?: string }[] = [];
  const fetched: string[] = [];
  let pickers = 0;
  let released = 0;
  const nativeFiles = loadNativeDownloads(async (command, args) => {
    if (command === "pick_native_download_directory") {
      pickers += 1;
      return "directory-token";
    }
    if (command === "release_native_download_directory") {
      assert.deepEqual(args, { token: "directory-token" });
      released += 1;
      return;
    }
    assert.equal(command, "save_native_file_in_directory");
    saved.push(args!);
    return "saved.png";
  });
  const download = loadDownloads({}, [], {}, undefined, (name) => fetched.push(name), {
    native: true,
    nativeFiles,
  });
  await download(Array.from({ length: 10 }, (_, index) => ({
    id: `image:${index}`,
    name: "same.png",
    sizeBytes: index % 2 ? null : 300 * 1024 * 1024,
  })));
  assert.deepEqual(saved, [
    "01-same.png", "02-same.png", "03-same.png", "04-same.png", "05-same.png",
    "06-same.png", "07-same.png", "08-same.png", "09-same.png", "10-same.png",
  ].map((fileName, index) => ({ token: "directory-token", url: `/download/image:${index}`, fileName })));
  assert.deepEqual(fetched, []);
  assert.equal(pickers, 1);
  assert.equal(released, 1);
});

test("cancelling the directory picker stops a batch without fetching or saving its files", async () => {
  const calls: string[] = [];
  const errors: unknown[] = [];
  const nativeFiles = loadNativeDownloads(async (command) => {
    calls.push(command);
    return null;
  });
  let lookups = 0;
  const download = loadDownloads({}, [], {}, undefined, undefined, {
    native: true,
    nativeFiles: { ...nativeFiles, downloadUrl: async () => { calls.push("example"); return undefined; } },
    errors,
    downloadUrl: async () => {
      lookups += 1;
      return "/download/image";
    },
  });
  await download([
    { id: "image:first", name: "first.png", sizeBytes: 1 },
    { id: "image:second", name: "second.png", sizeBytes: 1 },
  ], [cat]);
  assert.deepEqual(calls, ["pick_native_download_directory"]);
  assert.equal(lookups, 0);
  assert.deepEqual(errors, []);
});

test("a single Desktop image retains its individual save", async () => {
  const saved: File[] = [];
  let pickers = 0;
  const download = loadDownloads({}, saved, {}, undefined, undefined, {
    native: true,
    nativeFiles: {
      pickNativeDownloadDirectory: async () => {
        pickers += 1;
        return "directory-token";
      },
    },
  });
  await download([{ id: "image:first", name: "single.png", sizeBytes: 1 }]);
  assert.deepEqual(names(saved), ["single.png"]);
  assert.equal(pickers, 0);
});

test("a native batch stops after an account switch and a fresh attempt can save the full batch", async () => {
  const session = { epoch: 1 };
  const saved: string[] = [];
  let pickers = 0;
  let released = 0;
  let switchAccount = true;
  const nativeFiles = loadNativeDownloads(async (command, args) => {
    if (command === "pick_native_download_directory") return `directory-${++pickers}`;
    if (command === "release_native_download_directory") {
      released += 1;
      return;
    }
    assert.equal(command, "save_native_file_in_directory");
    saved.push(args!.url!);
    if (switchAccount) {
      session.epoch += 1;
      switchAccount = false;
    }
    return "saved.png";
  });
  const download = loadDownloads({}, [], {}, session, undefined, { native: true, nativeFiles });
  const images = [
    { id: "image:first", name: "first.png", sizeBytes: null },
    { id: "image:second", name: "second.png", sizeBytes: null },
  ];
  await download(images);
  assert.deepEqual(saved, ["/download/image:first"]);
  assert.equal(released, 1);
  await download(images);
  assert.deepEqual(saved, ["/download/image:first", "/download/image:first", "/download/image:second"]);
  assert.equal(pickers, 2);
  assert.equal(released, 2);
});

for (const failure of ["lookup", "save"]) {
  test(`a native batch reports a failed ${failure} but continues to the remaining images`, async () => {
    const attempted: string[] = [];
    const saved: string[] = [];
    const errors: unknown[] = [];
    let released = 0;
    const nativeFiles = loadNativeDownloads(async (command, args) => {
      if (command === "pick_native_download_directory") return "directory-token";
      if (command === "release_native_download_directory") {
        released += 1;
        return;
      }
      assert.equal(command, "save_native_file_in_directory");
      attempted.push(args!.url!);
      if (failure === "save" && args!.url === "/download/image:failed") throw new Error("Disk full");
      saved.push(args!.url!);
      return "saved.png";
    });
    const lookedUp: string[] = [];
    const download = loadDownloads({}, [], {}, undefined, undefined, {
      native: true,
      nativeFiles,
      errors,
      downloadUrl: async ({ id }) => {
        lookedUp.push(id);
        if (failure === "lookup" && id === "image:failed") throw new Error("Download failed with status 404");
        return `/download/${id}`;
      },
    });
    await download(["first", "failed", "remaining"].map((id) => ({
      id: `image:${id}`, name: `${id}.png`, sizeBytes: 1,
    })));
    assert.deepEqual(lookedUp, ["image:first", "image:failed", "image:remaining"]);
    assert.deepEqual(attempted, failure === "lookup"
      ? ["/download/image:first", "/download/image:remaining"]
      : ["/download/image:first", "/download/image:failed", "/download/image:remaining"]);
    assert.deepEqual(saved, ["/download/image:first", "/download/image:remaining"]);
    assert.equal(errors.length, 1);
    assert.equal(released, 1);
  });
}

test("cancelling a sequential export stops it and a later retry still saves every file", async () => {
  const saved: File[] = [];
  const attempts: string[] = [];
  const errors: unknown[] = [];
  let cancel = true;
  const download = loadDownloads({}, saved, {}, undefined, undefined, {
    native: true,
    errors,
    save: async (f) => {
      const image = f as File;
      attempts.push(image.name);
      if (cancel) throw cancelledDownload;
      saved.push(image);
    },
  });
  const files = [
    { name: "first.txt", sizeBytes: null, textOnly: true },
    { name: "second.txt", sizeBytes: null, textOnly: true },
  ];
  await download(files);
  assert.deepEqual(attempts, ["first.txt"]);
  assert.deepEqual(errors, []);
  cancel = false;
  await download(files);
  assert.deepEqual(names(saved), ["first.txt", "second.txt"]);
});

function loadDownloads(...args: Parameters<typeof loadActions>) {
  return loadActions(...args).downloadLibraryItems;
}

test("Start chat reads selected examples alongside uploads under the same file limit", async () => {
  const chats: string[][] = [];
  const { chatAboutItems } = loadActions({}, [], {}, undefined, undefined, {
    handoff: (files) => chats.push(files.map((file) => file.name)),
  });
  const upload = { name: "sunset.jpg", sizeBytes: 2 };
  await chatAboutItems(() => {}, [upload, cat]);
  await chatAboutItems(() => {}, [cat]);
  await chatAboutItems(() => {}, [upload, { ...cat, bytes: 21 * 1024 * 1024 }]);
  assert.deepEqual(chats, [["sunset.jpg", "cat.webp"], ["cat.webp"], ["sunset.jpg"]]);
  const examples = Array.from({ length: 10 }, (_, i) => ({ ...cat, id: String(i) }));
  await chatAboutItems(() => {}, [upload, ...examples]);
  assert.deepEqual(chats[3], ["sunset.jpg", ...examples.slice(0, 9).map((e) => e.id + ".webp")]);
});
