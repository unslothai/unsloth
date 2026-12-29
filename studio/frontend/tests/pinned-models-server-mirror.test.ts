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
type Edit = { id: string; kind: "add" | "remove" | "move"; pin: string };
type Patch = { list: keyof Lists; order: string[]; edits: Edit[] };

/** Stands in for the merge in routes/settings.py, which has its own tests. */
function serve(lists: Partial<Lists>): {
  server: Lists;
  patches: Patch[];
  loseReplies: (lost: boolean) => void;
} {
  const server: Lists = {
    pinned: null,
    connected: null,
    embedding: null,
    ...lists,
  };
  const patches: Patch[] = [];
  const applied = new Set<string>();
  let lost = false;
  setAuthFetchHandler((_url, init) => {
    if (init?.method === "PATCH") {
      const patch = JSON.parse(String(init.body)) as Patch;
      patches.push(patch);
      let pins = server[patch.list] ?? [];
      for (const { id, kind, pin } of patch.edits) {
        if (applied.has(id)) continue;
        applied.add(id);
        const present = pins.includes(pin);
        if (kind === "remove") pins = pins.filter((other) => other !== pin);
        else if (present === (kind === "move"))
          pins = [pin, ...pins.filter((other) => other !== pin)];
      }
      server[patch.list] = pins;
    }
    if (lost) throw new TypeError("Failed to fetch");
    return new Response(JSON.stringify(server), { status: 200 });
  });
  return { server, patches, loseReplies: (next) => (lost = next) };
}

const sentEdits = (patches: Patch[]) =>
  patches.map(({ list, edits }) => [
    list,
    ...edits.map(({ kind, pin }) => `${kind} ${pin}`),
  ]);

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
  assert.deepEqual(sentEdits(patches), [
    ["pinned", "add org/shared", "add org/local"],
  ]);
  assert.deepEqual(patches[0].order, ["org/shared", "org/local"]);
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
    connected: ["x", "y"],
    embedding: ["unsloth/bge-m3"],
  });
  await syncPins();
  const models = usePinnedModelsStore.getState();
  const connected = usePinnedConnectedModelsStore.getState();
  const edits: [() => void, ...string[]][] = [
    [() => models.movePinned("d", "a"), "pinned", "move d"],
    [() => models.replacePinned("b", "e"), "pinned", "remove b", "add e"],
    [() => toggle("a"), "pinned", "remove a"],
    [() => connected.movePinnedConnected("y", "x"), "connected", "move x"],
    [() => connected.togglePinnedConnected("z"), "connected", "add z"],
    [
      () => useEmbeddingPinsStore.getState().togglePin("unsloth/gemma"),
      "embedding",
      "add unsloth/gemma",
    ],
  ];
  for (const [edit, ...expected] of edits) {
    patches.length = 0;
    edit();
    await syncPins();
    assert.deepEqual(sentEdits(patches), [expected]);
  }
});

test("moving a repo with several quants sends only its own pins", async () => {
  reset();
  const { server, patches } = serve({
    pinned: ["a", "b", "c", "r::1", "r::2"],
  });
  await syncPins();
  server.pinned = ["a", "c", "r::1", "r::2"];
  usePinnedModelsStore.getState().moveRepoPinned("r", "a", "top");
  assert.deepEqual(pinned(), ["r::1", "r::2", "a", "b", "c"]);
  await syncPins();
  assert.deepEqual(sentEdits(patches), [["pinned", "move r::1", "move r::2"]]);
  assert.ok(!pinned().includes("b"), "a pin another browser removed came back");
});

test("an edit in a tab that missed another tab's edit keeps it", async () => {
  for (const [key, state, edit] of [
    [PINNED, usePinnedModelsStore, () => toggle("mine")],
    [
      CONNECTED,
      usePinnedConnectedModelsStore,
      () => usePinnedConnectedModelsStore.getState().togglePinnedConnected("mine"),
    ],
    [
      EMBEDDING,
      useEmbeddingPinsStore,
      () => useEmbeddingPinsStore.getState().togglePin("mine"),
    ],
  ] as const) {
    reset();
    const { patches } = serve({
      pinned: ["a"],
      connected: ["a"],
      embedding: ["a"],
    });
    await syncPins();
    // The other tab's write, before its storage event reaches this one.
    store.set(key, JSON.stringify(["other tab", "a"]));
    edit();
    assert.deepEqual(
      new Set(state.getState().pinned),
      new Set(["mine", "other tab", "a"]),
    );
    assert.deepEqual(JSON.parse(store.get(key) ?? ""), state.getState().pinned);
    assert.deepEqual(sentEdits(patches.splice(0)), []);
    await syncPins();
    assert.deepEqual(sentEdits(patches)[0].slice(1), ["add mine"]);
  }
});

test("an unpin resent after a lost reply does not undo a newer favorite", async () => {
  reset();
  const { server, loseReplies } = serve({ pinned: ["a", "b"] });
  await syncPins();
  loseReplies(true);
  toggle("a");
  await syncPins();
  assert.deepEqual(server.pinned, ["b"]);
  // Another browser favorites it again.
  server.pinned = ["a", "b"];
  loseReplies(false);
  reload();
  await syncPins();
  assert.deepEqual(server.pinned, ["a", "b"]);
  assert.deepEqual(pinned(), ["a", "b"]);
});

test("the first merge resent after a lost reply does not undo a newer removal", async () => {
  reset();
  setAuthFetchHandler(() => new Response("{}", { status: 503 }));
  await syncPins();
  toggle("x");
  await syncPins();
  const { server, loseReplies } = serve({ pinned: ["a"] });
  loseReplies(true);
  await syncPins();
  assert.deepEqual(server.pinned, ["x", "a"]);
  // Another browser removes it.
  server.pinned = ["a"];
  loseReplies(false);
  reload();
  await syncPins();
  assert.deepEqual(server.pinned, ["a"]);
  assert.deepEqual(pinned(), ["a"]);
});

test("removing a favorite before the first merge removes it from the account", async () => {
  reset();
  store.set(PINNED, JSON.stringify(["a", "b"]));
  reload();
  toggle("a");
  const { server } = serve({ pinned: ["a", "b", "c"] });
  await syncPins();
  assert.deepEqual(server.pinned, ["b", "c"]);
  assert.deepEqual(pinned(), ["b", "c"]);
});

test("each queued edit has its own storage key", async () => {
  reset();
  setAuthFetchHandler(() => new Response("{}", { status: 503 }));
  toggle("a");
  toggle("b");
  const keys = () =>
    [...store.keys()].filter((key) => key.startsWith("unsloth_pin_edit:"));
  assert.equal(keys().length, 2);
  // An unreadable entry does not stop the rest.
  store.set("unsloth_pin_edit:broken", "{");
  reload();
  const { server } = serve({ pinned: [] });
  await syncPins();
  assert.deepEqual(new Set(server.pinned), new Set(["a", "b"]));
  assert.deepEqual(keys(), ["unsloth_pin_edit:broken"]);
});

test("a server that lost its lists gets them back from this browser", async () => {
  reset();
  const { server } = serve({ pinned: ["a", "b"] });
  await syncPins();
  server.pinned = null;
  await syncPins();
  assert.deepEqual(new Set(server.pinned), new Set(["a", "b"]));
});

test("more edits than one request holds are sent in several", async () => {
  reset();
  setAuthFetchHandler(() => new Response("{}", { status: 503 }));
  const first = Array.from({ length: 1100 }, (_, n) => `org/${n}`);
  store.set(PINNED, JSON.stringify(first));
  reload();
  const { patches } = serve({ pinned: [] });
  await syncPins();
  assert.deepEqual(
    patches.map((patch) => patch.edits.length),
    [1024, 76],
  );
  assert.equal(pinned().length, 1100);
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
    assert.equal(requests, 2);
    assert.deepEqual(pinned(), stored ?? ["org/bad"]);
  }
});

test("a refused list does not lose another list's edits", async () => {
  reset();
  const { server } = serve({ pinned: ["a"], embedding: [] });
  await syncPins();
  setAuthFetchHandler(() => new Response("{}", { status: 503 }));
  toggle("bad");
  useEmbeddingPinsStore.getState().togglePin("unsloth/gemma");
  await syncPins();
  setAuthFetchHandler((_url, init) => {
    if (init?.method === "PATCH") {
      const patch = JSON.parse(String(init.body)) as Patch;
      if (patch.list === "pinned") return new Response("{}", { status: 422 });
      server[patch.list] = patch.edits.map((edit) => edit.pin);
    }
    return new Response(JSON.stringify(server));
  });
  await syncPins();
  assert.deepEqual(server.embedding, ["unsloth/gemma"]);
  assert.deepEqual(useEmbeddingPinsStore.getState().pinned, ["unsloth/gemma"]);
  assert.deepEqual(pinned(), ["a"]);
});

test("a few long drags in a long list stay a few edits", async () => {
  reset();
  const ids = Array.from({ length: 342 }, (_, n) => `org/${n}`);
  const { server } = serve({ pinned: ids });
  await syncPins();
  setAuthFetchHandler(() => new Response("{}", { status: 503 }));
  for (const [from, to] of [
    ["org/341", "org/0"],
    ["org/0", "org/340"],
    ["org/340", "org/341"],
  ])
    usePinnedModelsStore.getState().movePinned(from, to);
  toggle("org/new");
  await syncPins();
  const online = serve(server);
  await syncPins();
  assert.deepEqual(sentEdits(online.patches), [
    ["pinned", "move org/341", "move org/0", "move org/340", "add org/new"],
  ]);
  assert.ok(online.server.pinned?.includes("org/new"));
});

test("a late reply from before the account had a list does not bring a pin back", async () => {
  reset();
  const { server } = serve({ pinned: null });
  await syncPins();
  let reply: (response: Response) => void = () => undefined;
  setAuthFetchHandler(() => new Promise((resolve) => (reply = resolve)));
  const loading = syncPins();
  await new Promise((resolve) => setTimeout(resolve, 5));
  // Another tab adds a pin and the server confirms it, then another browser removes it.
  store.set(PINNED, JSON.stringify(["x"]));
  const later = serve({ ...server, pinned: [] });
  reply(new Response(JSON.stringify({ pinned: null })));
  await loading;
  await syncPins();
  assert.deepEqual(later.patches, []);
  assert.deepEqual(later.server.pinned, []);
  assert.deepEqual(JSON.parse(store.get(PINNED) ?? ""), []);
});
