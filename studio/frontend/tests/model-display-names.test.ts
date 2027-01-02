// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { beforeEach } from "node:test";

import type { PickerRow } from "../src/components/assistant-ui/composer-model-picker/picker-model.ts";
import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
const { store } = installLocalStorageFake();
const {
  hydrateModelDisplayNames,
  modelDisplayNameOf,
  normalizeModelDisplayName,
  useModelDisplayNamesStore,
} = await import("../src/features/model-picker/components/model-selector/model-display-names.ts");
const { filterRows, findChosenRow, isRenamable, shownName, sortDeviceRows, withDisplayNames } = await import(
  "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
);
const { browserAccountKey } = await import("../src/lib/account-transition.ts");
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");

const KEY = "unsloth_model_display_names:owner";
const REPO = "unsloth/Qwen4-35B-A3B-GGUF";
const state = () => useModelDisplayNamesStore.getState();

/** The real route's behaviour: only what is sent changes, null removes. */
function serve(names: Record<string, string>) {
  const server = { names, puts: [] as Record<string, string | null>[], up: true };
  setAuthFetchHandler((_url, init) => {
    if (!server.up) return new Response("{}", { status: 503 });
    if (init?.method === "PUT") {
      const sent = JSON.parse(String(init.body)).names as Record<string, string | null>;
      server.puts.push(sent);
      for (const [id, name] of Object.entries(sent)) {
        if (name === null) delete server.names[id];
        else server.names[id] = name;
      }
    }
    return new Response(JSON.stringify({ names: server.names }), { status: 200 });
  });
  return server;
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 1));
const cached = () => JSON.parse(store.get(KEY) ?? "{}");

beforeEach(async () => {
  store.clear();
  serve({});
  await hydrateModelDisplayNames();
});

/** What another tab leaves behind: a newer cache, whose storage event may not have arrived yet. */
function otherTabSaved(id: string, name: string, server: { names: Record<string, string> }) {
  store.set(KEY, JSON.stringify({ ...cached(), [id]: name }));
  server.names[id] = name;
}

test("a name shows at once, is saved, and an empty one restores the original", async () => {
  const server = serve({});
  const saving = state().setName(REPO, "  My   Qwen ");
  // Before the server answers.
  assert.equal(modelDisplayNameOf(state().names, REPO.toUpperCase()), "My Qwen");
  assert.deepEqual(cached(), {});
  assert.equal(await saving, true);
  assert.deepEqual(server.names, { [REPO.toLowerCase()]: "My Qwen" });
  assert.deepEqual(cached(), server.names);
  assert.equal(await state().setName(REPO, " "), true);
  assert.equal(modelDisplayNameOf(state().names, REPO), undefined);
  assert.deepEqual([server.names, cached()], [{}, {}]);
});

test("a name that could not be saved goes back to the one before", async () => {
  const server = serve({});
  await state().setName("org/a", "First");
  server.up = false;
  const saving = state().setName("org/a", "Second");
  assert.equal(state().names["org/a"], "Second");
  assert.equal(await saving, false);
  assert.deepEqual([state().names, cached()], [{ "org/a": "First" }, { "org/a": "First" }]);
  // Nothing is kept to overwrite another tab's name later.
  server.up = true;
  server.puts.length = 0;
  await state().setName("org/b", "B");
  assert.deepEqual(server.puts, [{ "org/b": "B" }]);
});

test("quick renames of one model end on the last", async () => {
  const server = serve({});
  const first = state().setName("org/a", "One");
  const second = state().setName("org/a", "Two");
  await first;
  assert.equal(state().names["org/a"], "Two");
  await second;
  assert.deepEqual([server.names, cached(), state().names], Array(3).fill({ "org/a": "Two" }));
});

/** The save commits, another tab then saves `[id, name]`, and only then does this tab hear back. */
async function overtakenSave(mine: string, id: string, name: string, serverUp = true, reset = false) {
  const server = serve(reset ? { [mine]: "Before" } : {});
  if (reset) await hydrateModelDisplayNames();
  let puts = 0;
  let release = () => {};
  setAuthFetchHandler(async (_url, init) => {
    if (init?.method !== "PUT") {
      return new Response(JSON.stringify({ names: server.names }), { status: serverUp ? 200 : 503 });
    }
    for (const [key, value] of Object.entries(JSON.parse(String(init.body)).names)) {
      if (value === null) delete server.names[key];
      else server.names[key] = String(value);
    }
    const answer = JSON.stringify({ names: server.names });
    puts += 1;
    await new Promise<void>((resolve) => {
      release = resolve;
    });
    return new Response(answer, { status: 200 });
  });
  const saving = state().setName(mine, reset ? "" : "Mine");
  while (puts === 0) await tick();
  otherTabSaved(id, name, server);
  release();
  assert.equal(await saving, true);
  assert.deepEqual(cached(), state().names);
  assert.deepEqual(state().names, server.names);
  return state().names;
}

test("a late save answer does not drop a name another tab saved meanwhile", async () => {
  const both = { "org/mine": "Mine", "org/other": "Other" };
  assert.deepEqual(await overtakenSave("org/mine", "org/other", "Other"), both);
});

test("a late save answer does not bring back a name another tab has replaced", async () => {
  assert.deepEqual(await overtakenSave("org/a", "org/a", "Newer"), { "org/a": "Newer" });
});

for (const reset of [false, true]) {
  for (const serverUp of [true, false]) {
    for (const [id, name] of [["org/other", "Other"], ["org/mine", "Newer"]]) {
      test(`an overtaken save matches the server: ${id}, reset ${reset}, reachable ${serverUp}`, async () => {
        await overtakenSave("org/mine", id, name, serverUp, reset);
      });
    }
  }
}

test("a list fetched before another tab's rename is fetched again", async () => {
  const server = serve({ "org/a": "A" });
  let gets = 0;
  setAuthFetchHandler(() => {
    const answer = JSON.stringify({ names: server.names });
    gets += 1;
    if (gets === 1) otherTabSaved("org/other", "Other", server);
    return new Response(answer, { status: 200 });
  });
  await hydrateModelDisplayNames();
  assert.equal(gets, 2);
  assert.deepEqual(state().names, { "org/a": "A", "org/other": "Other" });
});

test("an answer that arrives after an account switch is dropped", async () => {
  let puts = 0;
  setAuthFetchHandler(() => {
    puts += 1;
    // Another tab signs in as Bob and clears the previous account's keys.
    store.clear();
    store.set("unsloth.browser-account.v1", "account:bob-id:bob");
    return new Response(JSON.stringify({ names: { "org/a": "Alice's" } }), { status: 200 });
  });
  assert.equal(browserAccountKey(), "owner");
  const first = state().setName("org/a", "Alice's");
  // Queued before the switch, so it must not be sent as Bob.
  const second = state().setName("org/b", "Alice's too");
  await Promise.all([first, second]);
  assert.equal(browserAccountKey(), "bob-id");
  assert.equal(puts, 1);
  assert.deepEqual([...store.keys()], ["unsloth.browser-account.v1"]);
  assert.deepEqual(state().names, {});
});

test("an answer that lands while an account switch clears storage is not the next account's", async () => {
  setAuthFetchHandler(() => {
    // transitionBrowserAccount clears first and names the new account last.
    store.clear();
    return new Response(JSON.stringify({ names: { "org/a": "Alice's" } }), { status: 200 });
  });
  await hydrateModelDisplayNames();
  store.set("unsloth.browser-account.v1", "account:bob-id:bob");
  const url = new URL("../src/features/model-picker/components/model-selector/model-display-names.ts?bob", import.meta.url).href;
  const bobsPage = (await import(url)) as { useModelDisplayNamesStore: typeof useModelDisplayNamesStore };
  assert.notEqual(bobsPage.useModelDisplayNamesStore, useModelDisplayNamesStore);
  assert.deepEqual(bobsPage.useModelDisplayNamesStore.getState().names, {});
});

test("a retry after an account switch is not sent", async () => {
  let sent = 0;
  // authFetch's own order: an expired token's 401, a refresh, then the same body with the current token.
  setAuthFetchHandler((_url, _init, options) => {
    sent += 1;
    store.clear();
    store.set("unsloth.browser-account.v1", "account:bob-id:bob");
    options?.beforeRetry?.();
    sent += 1;
    return new Response(JSON.stringify({ names: { "org/a": "Alice's" } }), { status: 200 });
  });
  assert.equal(await state().setName("org/a", "Alice's"), true);
  assert.equal(sent, 1);
  assert.deepEqual([state().names, [...store.keys()]], [{}, ["unsloth.browser-account.v1"]]);
});

test("a full browser storage does not lose names", async (t) => {
  const server = serve({});
  await state().setName("org/a", "A");
  t.mock.method(localStorage, "setItem", () => {
    throw new Error("QuotaExceededError");
  });
  assert.equal(await state().setName("org/b", "B"), true);
  assert.equal(await state().setName("org/c", "C"), true);
  const all = { "org/a": "A", "org/b": "B", "org/c": "C" };
  assert.deepEqual([server.names, state().names], [all, all]);
});

test("local paths keep their case, and unusual ids are not mistaken for names", async () => {
  serve({});
  await state().setName("/models/A.gguf", "Big A");
  assert.equal(modelDisplayNameOf(state().names, "/models/A.gguf"), "Big A");
  assert.equal(modelDisplayNameOf(state().names, "/models/a.gguf"), undefined);
  assert.equal(modelDisplayNameOf(state().names, "constructor"), undefined);
  assert.equal([...normalizeModelDisplayName("😀".repeat(100))].length, 80);
});

test("rows show, sort and search by the given name but keep their identity", () => {
  const row = (id: string, kind: "gguf" | "hub" | "external"): PickerRow => ({
    key: `${kind}:${id}`, id, label: id.split("/")[1], tab: "device", kind,
  });
  const names: Record<string, string> = { [REPO]: "Zebra", "a/ext": "Never" };
  const listed = [row(REPO, "gguf"), row("a/Mistral", "gguf"), row(REPO, "hub"), row("a/ext", "external")];
  const rows = withDisplayNames(listed, (id) => names[id]);
  assert.deepEqual(rows.map(shownName), ["Zebra", "Mistral", "Qwen4-35B-A3B-GGUF", "ext"]);
  // Icons and makers read the label.
  assert.equal(rows[0].label, "Qwen4-35B-A3B-GGUF");
  assert.equal(rows[1], listed[1]);
  assert.equal(findChosenRow(rows, REPO)?.displayName, "Zebra");
  const sorted = sortDeviceRows(rows.slice(0, 2), "name", () => -1);
  assert.deepEqual(sorted.map(shownName), ["Mistral", "Zebra"]);
  for (const query of ["zebra", "qwen4"]) {
    assert.ok(filterRows(rows, "device", query, () => false).includes(rows[0]), query);
  }
});

test("a loaded model shows its name before the device listing arrives, and is renamed only after", () => {
  const path = "/hf/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/abc/Q4_K_M.gguf";
  const stand = (id: string, aliases?: string[]): PickerRow => ({
    key: `loaded:${id}`, id, label: "Qwen4", tab: "device", kind: "loaded", aliases, loaded: true,
  });
  const names: Record<string, string> = { [REPO]: "Mine", "/models/A.gguf": "Big A" };
  const rows = withDisplayNames([stand(path, [REPO]), stand("/models/A.gguf", ["A.gguf"]), stand("org/b")], (id) => names[id]);
  assert.deepEqual(rows.map(shownName), ["Mine", "Big A", "Qwen4"]);
  assert.equal(rows.some(isRenamable), false);
  for (const kind of ["gguf", "cached", "local", "localGguf"] as const) assert.equal(isRenamable({ kind }), true);
  for (const kind of ["hub", "npu", "external"] as const) assert.equal(isRenamable({ kind }), false);
});
