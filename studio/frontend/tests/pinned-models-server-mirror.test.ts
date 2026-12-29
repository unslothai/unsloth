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
type Change = { base: string[]; pins: string[] };
type Patch = Partial<Record<keyof Lists, Change>>;

/** Stands in for the merge in routes/settings.py, which has its own tests. */
function serve(lists: Partial<Lists>): { server: Lists; patches: Patch[] } {
  const server: Lists = {
    pinned: null,
    connected: null,
    embedding: null,
    ...lists,
  };
  const patches: Patch[] = [];
  setAuthFetchHandler((_url, init) => {
    if (init?.method === "PATCH") {
      const patch = JSON.parse(String(init.body)) as Patch;
      patches.push(patch);
      for (const [list, { base, pins }] of Object.entries(patch)) {
        const stored = server[list as keyof Lists];
        server[list as keyof Lists] = stored
          ? [
              ...pins.filter((id) => !base.includes(id) && !stored.includes(id)),
              ...stored.filter((id) => pins.includes(id) || !base.includes(id)),
            ]
          : pins;
      }
    }
    return new Response(JSON.stringify(server), { status: 200 });
  });
  return { server, patches };
}

const goOffline = () =>
  setAuthFetchHandler(() => {
    throw new TypeError("Failed to fetch");
  });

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

test("refreshing unchanged lists does not rewrite storage", async (t) => {
  reset();
  serve({ pinned: ["a"], connected: ["b"], embedding: ["c"] });
  await syncPins();
  const writes = t.mock.method(localStorage, "setItem");
  await syncPins();
  assert.equal(writes.mock.callCount(), 0);
  toggle("d");
  await syncPins();
  assert.deepEqual(writes.mock.calls.map(({ arguments: [key] }) => key), [
    PINNED, "unsloth_pins_synced:pinned",
  ]);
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
    { pinned: { base: [], pins: ["org/shared", "org/local"] } },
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

test("an edit in any list sends that list and what it was after the last sync", async () => {
  reset();
  const { patches } = serve({
    pinned: ["a", "b"],
    connected: ["x", "y"],
    embedding: ["unsloth/bge-m3"],
  });
  await syncPins();
  usePinnedModelsStore.getState().movePinned("b", "a");
  await syncPins();
  usePinnedConnectedModelsStore.getState().togglePinnedConnected("x");
  await syncPins();
  useEmbeddingPinsStore.getState().togglePin("unsloth/gemma");
  await syncPins();
  assert.deepEqual(patches, [
    { pinned: { base: ["a", "b"], pins: ["b", "a"] } },
    { connected: { base: ["x", "y"], pins: ["y"] } },
    {
      embedding: {
        base: ["unsloth/bge-m3"],
        pins: ["unsloth/bge-m3", "unsloth/gemma"],
      },
    },
  ]);
});

test("edits that could not be sent survive a reload", async () => {
  reset();
  serve({ pinned: ["org/a", "org/b"] });
  await syncPins();
  goOffline();
  toggle("org/a");
  toggle("org/offline");
  await syncPins();
  reload();
  const { server } = serve({ pinned: ["org/remote", "org/a", "org/b"] });
  await syncPins();
  assert.deepEqual(server.pinned, ["org/offline", "org/remote", "org/b"]);
  assert.deepEqual(pinned(), server.pinned);
});

test("a pin added before the first load answers joins the account's list", async () => {
  for (const status of [500, 404]) {
    reset();
    setAuthFetchHandler(() => new Response("{}", { status }));
    await syncPins();
    toggle("org/offline");
    await syncPins();
    const { server } = serve({ pinned: ["org/remote"] });
    await syncPins();
    assert.deepEqual(server.pinned, ["org/offline", "org/remote"]);
    assert.deepEqual(pinned(), server.pinned);
  }
});

test("an edit made while a reply is on its way is not overwritten by it", async () => {
  reset();
  const { server } = serve({ pinned: ["org/a"] });
  await syncPins();
  toggle("org/first");
  toggle("org/second");
  toggle("org/a");
  await syncPins();
  assert.deepEqual(new Set(server.pinned), new Set(["org/first", "org/second"]));
  assert.deepEqual(pinned(), server.pinned);
});

test("a reply older than another tab's sync is dropped", async () => {
  reset();
  const { server } = serve({ pinned: ["a"] });
  await syncPins();
  let reply!: (response: Response) => void;
  const requested = new Promise<void>((ready) => {
    setAuthFetchHandler(() => new Promise((resolve) => {
      reply = resolve;
      ready();
    }));
  });
  const loading = syncPins();
  await requested;
  // Another tab adds a pin and syncs it.
  for (const key of [PINNED, "unsloth_pins_synced:pinned"])
    store.set(key, JSON.stringify(["x", "a"]));
  const later = serve({ ...server, pinned: ["x", "a"] });
  reply(new Response(JSON.stringify({ pinned: ["a"] })));
  await loading;
  assert.deepEqual(later.patches, []);
  assert.deepEqual(JSON.parse(store.get(PINNED) ?? ""), ["x", "a"]);
});

test("a server that lost its lists gets them back from this browser", async () => {
  for (const edit of [() => undefined, () => toggle("a")]) {
    reset();
    const { server } = serve({ pinned: ["a", "b"] });
    await syncPins();
    server.pinned = null;
    edit();
    const expected = pinned();
    await syncPins();
    assert.deepEqual(server.pinned, expected);
    assert.ok(expected.includes("b"));
    assert.deepEqual(pinned(), expected);
  }
});

test("a sync during a drag does not lose the other device's pin", async () => {
  reset();
  const { server } = serve({ pinned: ["a", "b"] });
  await syncPins();
  usePinnedModelsStore.getState().beginPinnedDrag();
  server.pinned = ["remote", "a", "b"];
  await syncPins();
  usePinnedModelsStore.getState().movePinned("b", "a");
  usePinnedModelsStore.getState().endPinnedDrag(true);
  await syncPins();
  assert.deepEqual(new Set(server.pinned), new Set(["remote", "a", "b"]));
  assert.deepEqual(pinned(), server.pinned);
});

function refuseStorageWrites(t: { after: (fn: () => void) => void }) {
  const setItem = localStorage.setItem;
  const restore = () => {
    localStorage.setItem = setItem;
  };
  localStorage.setItem = () => {
    throw new Error("QuotaExceededError");
  };
  t.after(restore);
  return restore;
}

test("edits reach the server while the browser storage refuses writes", async (t) => {
  reset();
  const { server } = serve({ pinned: ["a"] });
  await syncPins();
  refuseStorageWrites(t);
  toggle("b");
  await syncPins();
  assert.deepEqual(server.pinned, ["b", "a"]);
  server.pinned = ["remote", "b", "a"];
  await syncPins();
  toggle("b");
  await syncPins();
  assert.deepEqual(server.pinned, ["remote", "a"]);
});

test("a retry after a failed write keeps a pin synced by another tab", async (t) => {
  reset();
  serve({ pinned: ["a"] });
  await syncPins();
  goOffline();
  const acceptWrites = refuseStorageWrites(t);
  toggle("org/long-model-name");
  await syncPins();
  acceptWrites();
  const { server } = serve({ pinned: ["c", "a"] });
  for (const key of [PINNED, "unsloth_pins_synced:pinned"])
    store.set(key, JSON.stringify(server.pinned));
  await syncPins();
  assert.deepEqual(server.pinned, ["org/long-model-name", "c", "a"]);
  assert.deepEqual(pinned(), server.pinned);
});

test("a pin added while storage refused writes survives a reload once it accepts them", async (t) => {
  reset();
  const { server } = serve({ pinned: ["a"] });
  await syncPins();
  const acceptWrites = refuseStorageWrites(t);
  toggle("b");
  await syncPins();
  acceptWrites();
  await syncPins();
  reload();
  await syncPins();
  assert.deepEqual(server.pinned, ["b", "a"]);
  assert.deepEqual(pinned(), ["b", "a"]);
});

test("a connected pin storage once refused stays removed when another browser removes it", async (t) => {
  reset();
  const connected = () => usePinnedConnectedModelsStore.getState();
  const { server } = serve({ connected: ["a"] });
  await syncPins();
  const acceptWrites = refuseStorageWrites(t);
  connected().togglePinnedConnected("b");
  await syncPins();
  assert.deepEqual(server.connected, ["b", "a"]);
  acceptWrites();
  await syncPins();
  server.connected = ["a"];
  await syncPins();
  assert.deepEqual(connected().pinned, ["a"]);
  connected().togglePinnedConnected("c");
  await syncPins();
  assert.deepEqual(server.connected, ["c", "a"]);
});

test("a connected pin a retry saved stays removed when another tab removes it", async (t) => {
  reset();
  const connected = () => usePinnedConnectedModelsStore.getState();
  const { server } = serve({ connected: ["a"] });
  await syncPins();
  const acceptWrites = refuseStorageWrites(t);
  connected().togglePinnedConnected("b");
  await syncPins();
  acceptWrites();
  await syncPins();
  assert.deepEqual(JSON.parse(store.get(CONNECTED) ?? "null"), ["b", "a"]);
  // Another tab removes it and syncs.
  server.connected = ["a"];
  for (const key of [CONNECTED, "unsloth_pins_synced:connected"])
    store.set(key, JSON.stringify(["a"]));
  connected().togglePinnedConnected("c");
  await syncPins();
  assert.deepEqual(server.connected, ["c", "a"]);
  assert.deepEqual(connected().pinned, ["c", "a"]);
});

test("an edit whose reply was lost is replayed before the next one", async () => {
  reset();
  const { server } = serve({ pinned: ["org/a"] });
  await syncPins();
  setAuthFetchHandler((_url, init) => {
    if (init?.method === "PATCH") {
      server.pinned = [];
      throw new TypeError("Failed to fetch");
    }
    return new Response(JSON.stringify(server), { status: 200 });
  });
  toggle("org/a");
  await syncPins();
  const online = serve({ pinned: server.pinned });
  toggle("org/a");
  await syncPins();
  assert.deepEqual(online.server.pinned, ["org/a"]);
  assert.deepEqual(pinned(), ["org/a"]);
  assert.equal(store.get("unsloth_pins_sent:pinned"), undefined);
});
