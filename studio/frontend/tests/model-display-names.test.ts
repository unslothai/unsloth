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
const { filterRows, findChosenRow, shownName, sortDeviceRows, withDisplayNames } = await import(
  "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
);
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");

const KEY = "unsloth_model_display_names";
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

beforeEach(() => {
  store.clear();
  useModelDisplayNamesStore.setState({ names: {}, unsaved: {} });
});

test("a name is saved here and on the server, and an empty one restores the original", async () => {
  const server = serve({ "org/other": "Other" });
  state().setName(REPO, "  My   Qwen ");
  // At once, before the server answers.
  assert.equal(modelDisplayNameOf(state().names, REPO.toUpperCase()), "My Qwen");
  await hydrateModelDisplayNames();
  assert.deepEqual(server.names, { "org/other": "Other", [REPO.toLowerCase()]: "My Qwen" });
  assert.deepEqual(state().unsaved, {});
  assert.deepEqual(JSON.parse(store.get(KEY) ?? "").names, server.names);
  state().setName(REPO, " ");
  await hydrateModelDisplayNames();
  assert.equal(modelDisplayNameOf(state().names, REPO), undefined);
  assert.deepEqual(server.names, { "org/other": "Other" });
});

test("a name given while the server is away is kept and sent later", async () => {
  const server = serve({ "org/other": "Other" });
  server.up = false;
  state().setName(REPO, "Mine");
  await hydrateModelDisplayNames();
  assert.equal(modelDisplayNameOf(state().names, REPO), "Mine");
  assert.deepEqual(JSON.parse(store.get(KEY) ?? "").unsaved, { [REPO.toLowerCase()]: "Mine" });
  server.up = true;
  await hydrateModelDisplayNames();
  assert.deepEqual(server.names, { "org/other": "Other", [REPO.toLowerCase()]: "Mine" });
  assert.deepEqual(state().names, server.names);
  assert.deepEqual(state().unsaved, {});
});

/** What another tab leaves behind: a newer shared copy, whose storage event may not have arrived yet. */
function otherTabSaved(id: string, name: string, server: { names: Record<string, string> }) {
  const shared = JSON.parse(store.get(KEY) ?? "{}");
  store.set(KEY, JSON.stringify({ unsaved: {}, ...shared, names: { ...shared.names, [id]: name } }));
  server.names[id] = name;
}

test("a late save answer does not drop a name another tab saved meanwhile", async () => {
  const server = serve({});
  let release = () => {};
  setAuthFetchHandler(async (_url, init) => {
    const { names } = JSON.parse(String(init?.body));
    Object.assign(server.names, names);
    // Written before the other tab's save, delivered after it.
    const answer = JSON.stringify({ names: server.names });
    await new Promise<void>((resolve) => {
      release = resolve;
    });
    return new Response(answer, { status: 200 });
  });
  state().setName("org/mine", "Mine");
  while (!("org/mine" in server.names)) await new Promise((resolve) => setTimeout(resolve, 1));
  otherTabSaved("org/other", "Other", server);
  release();
  while (Object.keys(state().unsaved).length > 0) await new Promise((resolve) => setTimeout(resolve, 1));
  assert.deepEqual(state().names, { "org/mine": "Mine", "org/other": "Other" });
  assert.deepEqual(JSON.parse(store.get(KEY) ?? ""), { names: state().names, unsaved: {} });
});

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

test("a rename does not resend what another tab is still saving", async () => {
  const server = serve({});
  store.set(KEY, JSON.stringify({ names: { "org/other": "Old" }, unsaved: { "org/other": "Old" } }));
  state().setName("org/mine", "Mine");
  while (server.puts.length === 0) await new Promise((resolve) => setTimeout(resolve, 1));
  assert.deepEqual(server.puts, [{ "org/mine": "Mine" }]);
  await hydrateModelDisplayNames();
  assert.deepEqual(server.names, { "org/mine": "Mine", "org/other": "Old" });
});

test("a failed rename does not overwrite another tab's later name for that model", async () => {
  const server = serve({});
  server.up = false;
  state().setName("org/a", "Old");
  // Loading again would resend it too.
  await hydrateModelDisplayNames();
  store.set(KEY, JSON.stringify({ names: { "org/a": "New" }, unsaved: {} }));
  server.names["org/a"] = "New";
  server.up = true;
  state().setName("org/b", "B");
  await hydrateModelDisplayNames();
  assert.deepEqual(server.puts, [{ "org/b": "B" }]);
  assert.deepEqual(server.names, { "org/a": "New", "org/b": "B" });
  assert.deepEqual(state().names, server.names);
});

test("a save overtaken by another tab's name for that model leaves the newer name on the server", async () => {
  const server = serve({});
  let puts = 0;
  setAuthFetchHandler((_url, init) => {
    if (init?.method === "PUT") {
      puts += 1;
      // The other tab's save lands first, this older one last.
      if (puts === 1) otherTabSaved("org/a", "New", server);
      Object.assign(server.names, JSON.parse(String(init.body)).names);
      if (puts === 1) store.set(KEY, JSON.stringify({ names: { "org/a": "New" }, unsaved: {} }));
    }
    return new Response(JSON.stringify({ names: server.names }), { status: 200 });
  });
  state().setName("org/a", "Old");
  while (puts < 2) await new Promise((resolve) => setTimeout(resolve, 1));
  await hydrateModelDisplayNames();
  assert.equal(puts, 2);
  assert.deepEqual(server.names, { "org/a": "New" });
  assert.deepEqual([state().names, state().unsaved], [{ "org/a": "New" }, {}]);
});

test("local paths keep their case, and unusual ids are not mistaken for names", () => {
  serve({});
  state().setName("/models/A.gguf", "Big A");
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
