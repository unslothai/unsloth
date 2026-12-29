// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
const { store } = installLocalStorageFake();

const { syncPins, resetPinsMirrorForTests } = await import(
  "../src/lib/pins-mirror.ts"
);
const { usePinnedModelsStore } = await import(
  "../src/features/model-picker/components/model-selector/pinned-models.ts"
);
const { usePinnedConnectedModelsStore } = await import(
  "../src/features/model-picker/components/model-selector/pinned-connected-models.ts"
);
const { useEmbeddingPinsStore } = await import(
  "../src/features/settings/stores/embedding-pins-store.ts"
);
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");

const PINNED = "unsloth_pinned_models";
const CONNECTED = "unsloth_pinned_connected_models";

const EMBEDDING = "unsloth_embedding_pins";

type Lists = Record<"pinned" | "connected" | "embedding", string[] | null>;
type Edits = Partial<Record<keyof Lists, { ids: string[]; changed: string[] }>>;

/** Stands in for the merge in routes/settings.py, which has its own tests. */
function serve(lists: Partial<Lists>): { server: Lists; patches: Edits[] } {
  const server: Lists = {
    pinned: null,
    connected: null,
    embedding: null,
    ...lists,
  };
  const patches: Edits[] = [];
  setAuthFetchHandler((_url, init) => {
    if (init?.method === "PATCH") {
      const edits = JSON.parse(String(init.body)) as Edits;
      patches.push(edits);
      for (const [list, edit] of Object.entries(edits) as [
        keyof Lists,
        { ids: string[]; changed: string[] },
      ][]) {
        const kept = (server[list] ?? []).filter(
          (id) => !edit.changed.includes(id),
        );
        const added = edit.ids.filter((id) => edit.changed.includes(id));
        server[list] = [...added, ...kept];
      }
    }
    return new Response(JSON.stringify(server), { status: 200 });
  });
  return { server, patches };
}

const pinned = () => usePinnedModelsStore.getState().pinned;
const toggle = (id: string, quant?: string) =>
  usePinnedModelsStore.getState().togglePinned(id, quant);

function reset(): void {
  setAuthFetchHandler(null);
  store.clear();
  reload();
}

/** A page load: storage stays, module state does not. */
function reload(): void {
  resetPinsMirrorForTests();
  const saved = (key: string) => JSON.parse(store.get(key) ?? "[]");
  usePinnedModelsStore.setState({ pinned: saved(PINNED) });
  usePinnedConnectedModelsStore.setState({ pinned: saved(CONNECTED) });
  useEmbeddingPinsStore.setState({ pinned: saved(EMBEDDING) });
}

test("an account switch's empty browser gets its pins back from the server", async () => {
  reset();
  const { patches } = serve({
    pinned: ["org/a::Q4_K_M", "org/b"],
    connected: ["external::c1::gpt"],
    embedding: ["unsloth/bge-m3"],
  });
  await syncPins();
  assert.deepEqual(pinned(), ["org/a::Q4_K_M", "org/b"]);
  assert.deepEqual(usePinnedConnectedModelsStore.getState().pinned, [
    "external::c1::gpt",
  ]);
  assert.deepEqual(useEmbeddingPinsStore.getState().pinned, ["unsloth/bge-m3"]);
  assert.equal(store.get(PINNED), JSON.stringify(["org/a::Q4_K_M", "org/b"]));
  assert.equal(store.get(CONNECTED), JSON.stringify(["external::c1::gpt"]));
  assert.deepEqual(patches, []);
});

test("an account the server has no pins for is seeded from this browser", async () => {
  reset();
  store.set(PINNED, JSON.stringify(["org/local"]));
  reload();
  const { server } = serve({});
  await syncPins();
  assert.deepEqual(server.pinned, ["org/local"]);
  assert.equal(server.connected, null);
});

test("lists that differ are merged once, then the server's list wins", async () => {
  reset();
  store.set(PINNED, JSON.stringify(["org/shared", "org/local"]));
  reload();
  const { server, patches } = serve({ pinned: ["org/remote", "org/shared"] });
  await syncPins();
  assert.deepEqual(patches, [
    { pinned: { ids: ["org/shared", "org/local"], changed: ["org/local"] } },
  ]);
  assert.deepEqual(pinned(), ["org/local", "org/remote", "org/shared"]);

  server.pinned = ["org/remote"];
  reload();
  await syncPins();
  assert.deepEqual(pinned(), ["org/remote"]);
  assert.equal(patches.length, 1);
});

test("an edit from an out-of-date browser keeps the other device's pins", async () => {
  reset();
  const { server } = serve({ pinned: ["org/a"] });
  await syncPins();
  server.pinned = ["org/remote", "org/a"];
  toggle("org/new");
  await syncPins();
  assert.deepEqual(server.pinned, ["org/new", "org/remote", "org/a"]);
  assert.deepEqual(pinned(), server.pinned);
});

test("only the pins an edit touched are sent, in every list", async () => {
  reset();
  const { patches } = serve({
    pinned: ["a", "b", "c", "d"],
    connected: [],
    embedding: ["unsloth/bge-m3"],
  });
  await syncPins();
  const { movePinned, replacePinned } = usePinnedModelsStore.getState();
  const edits: [() => void, keyof Lists, string[]][] = [
    [() => movePinned("d", "a"), "pinned", ["d"]],
    [() => movePinned("d", "c"), "pinned", ["d"]],
    [() => replacePinned("b", "e"), "pinned", ["e", "b"]],
    [() => toggle("a"), "pinned", ["a"]],
    [
      () =>
        usePinnedConnectedModelsStore
          .getState()
          .togglePinnedConnected("external::c1::gpt"),
      "connected",
      ["external::c1::gpt"],
    ],
    [
      () => useEmbeddingPinsStore.getState().togglePin("unsloth/gemma"),
      "embedding",
      ["unsloth/gemma"],
    ],
  ];
  for (const [edit, list, changed] of edits) {
    patches.length = 0;
    edit();
    await syncPins();
    assert.equal(patches.length, 1);
    assert.deepEqual(Object.keys(patches[0]), [list]);
    assert.deepEqual(patches[0][list]?.changed, changed);
  }
});

test("a failed first load and a failed save are both sent after a reload", async () => {
  for (const status of [500, 404, "drop"] as const) {
    reset();
    setAuthFetchHandler(() => {
      if (status === "drop") throw new TypeError("Failed to fetch");
      return new Response("{}", { status });
    });
    await syncPins();
    toggle("org/offline");
    await syncPins();
    assert.deepEqual(pinned(), ["org/offline"]);
    reload();
    const { server } = serve({ pinned: ["org/remote"] });
    await syncPins();
    assert.deepEqual(server.pinned, ["org/offline", "org/remote"]);
    assert.deepEqual(pinned(), server.pinned);
  }
});

test("an unpin that could not be sent is not undone by the server's list", async () => {
  reset();
  serve({ pinned: ["org/a", "org/b"] });
  await syncPins();
  setAuthFetchHandler(() => new Response("{}", { status: 503 }));
  toggle("org/a");
  await syncPins();
  reload();
  const { server } = serve({ pinned: ["org/remote", "org/a", "org/b"] });
  await syncPins();
  assert.deepEqual(server.pinned, ["org/remote", "org/b"]);
  assert.deepEqual(pinned(), server.pinned);
});

test("an edit made while a reply is on its way is not overwritten by it", async () => {
  reset();
  const { server } = serve({ pinned: ["org/a"] });
  await syncPins();
  const loading = syncPins();
  toggle("org/new");
  await loading;
  assert.deepEqual(server.pinned, ["org/new", "org/a"]);
  assert.deepEqual(pinned(), server.pinned);
});

test("pins the server refuses do not block or repeat the sync", async () => {
  for (const stored of [["org/remote"], null]) {
    reset();
    store.set(PINNED, JSON.stringify(["org/bad"]));
    reload();
    let requests = 0;
    setAuthFetchHandler((_url, init) => {
      if (++requests > 10) throw new Error("the sync does not stop");
      return init?.method === "PATCH"
        ? new Response("{}", { status: 422 })
        : new Response(JSON.stringify({ pinned: stored }));
    });
    await syncPins();
    assert.equal(requests, 3);
    assert.deepEqual(pinned(), stored ?? ["org/bad"]);
  }
});
