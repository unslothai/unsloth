// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const section = (source: string, start: string, end: string) => {
  const from = source.indexOf(start);
  const to = source.indexOf(end, from + start.length);
  assert.ok(from !== -1 && to !== -1, `expected to find ${start} then ${end}`);
  return source.slice(from, to);
};

function build<T>(expression: string, scope: Record<string, unknown>): T {
  const code = stripTypeScriptTypes(`const built = ${expression};`);
  return new Function(...Object.keys(scope), `${code}\nreturn built;`)(...Object.values(scope)) as T;
}

const resolveResidentInitialConfig = () => ({ config: { from: "local" }, remembered: false });
const currentRuntimePerModelConfig = () => ({});
type Pick = { id: string; config?: unknown };
type Load = (pick: Pick) => Promise<void>;

function pendingLookup() {
  let resolve!: (row: unknown) => void;
  const promise = new Promise<unknown>((settle) => {
    resolve = settle;
  });
  return { promise, resolve };
}

function modelSlot(leftAccount = () => false) {
  const runtime = readSrc("features/chat/hooks/use-chat-model-runtime.ts");
  const claim = section(
    runtime,
    "const loadIntentId = ++modelSelectionIntentEpoch;",
    "// A prior run may have failed while this pick was waiting",
  );
  const loaded: Pick[] = [];
  const selectModel = build<Load>(
    `((modelSelectionIntentEpoch) => async (selection) => {
      const modelId = selection.id;
      const nativePathToken = null, adoptOnly = false;
      let keepSpeculative = false;
      ${claim}
      loaded.push({ id: selection.id, config: selection.config });
    })(0)`,
    {
      loaded,
      leftAccount,
      activeLoadRunRef: { current: null },
      isLocalModelPath: () => true,
      isOllamaModelId: () => false,
      useChatRuntimeStore: { getState: () => ({ hfToken: null }) },
    },
  );
  return { loaded, selectModel };
}

function reloadWith(selectModel: Load, resolvePickConfig: () => Promise<unknown>) {
  const hook = readSrc("features/api-monitor/use-api-model-reload.ts");
  return build<Load>(
    section(hook, "async (target: ReloadSelection) => {", ",\n    [selectModel, loadNpuModel],"),
    { selectModel, resolvePickConfig, resolveResidentInitialConfig, currentRuntimePerModelConfig, isNpuModelId: () => false },
  );
}

test("an API page reload loads with the saved settings", async () => {
  const { loaded, selectModel } = modelSlot();
  await reloadWith(selectModel, async () => ({ nBatch: 512 }))({ id: "a" });
  assert.deepEqual(loaded, [{ id: "a", config: { nBatch: 512 } }]);
});

test("a reload drops saved settings returned after an account switch", async () => {
  let switched = false;
  const { loaded, selectModel } = modelSlot(() => switched);
  const lookup = pendingLookup();
  const reload = reloadWith(selectModel, () => lookup.promise)({ id: "a" });
  switched = true;
  lookup.resolve({ nBatch: 512 });
  await reload;
  assert.deepEqual(loaded, []);
});

test("a reload still reading its saved settings yields to a later pick", async () => {
  const { loaded, selectModel } = modelSlot();
  const lookup = pendingLookup();
  const reload = reloadWith(selectModel, () => lookup.promise)({ id: "a" });
  await selectModel({ id: "b" });
  lookup.resolve({ nBatch: 512 });
  await reload;
  assert.deepEqual(loaded.map((pick) => pick.id), ["b"]);
});

test("the API page picker claims the load before it reads the saved settings", () => {
  const controls = readSrc("features/api-monitor/components/api-model-load-controls.tsx");
  assert.match(controls, /await selectModel\(localSelection\(value, meta\)\);/);
  assert.match(controls, /loadConfig: meta\?\.config \? undefined : saved,/);
});

function paneLoad(loadPaneModel: Load, resolvePickConfig: () => Promise<unknown>, signal: AbortSignal) {
  const page = readSrc("features/chat/chat-page.tsx");
  const at = page.indexOf("cancelLoad: () => void cancelPaneModelLoad(),");
  const property = section(page.slice(at), "load: ", ",\n          },\n          signal,");
  return build<() => Promise<void>>(property.slice("load: ".length), {
    loadPaneModel,
    resolvePickConfig,
    signal,
    sel: { id: "a" },
    resolveResidentInitialConfig,
    currentRuntimePerModelConfig,
  });
}

test("a compare pane stopped while reading its saved settings does not load", async () => {
  for (const stop of [false, true]) {
    const { loaded, selectModel } = modelSlot();
    const controller = new AbortController();
    const lookup = pendingLookup();
    const pending = paneLoad(selectModel, () => lookup.promise, controller.signal)();
    if (stop) controller.abort();
    lookup.resolve({ nBatch: 512 });
    await (stop ? assert.rejects(pending, { name: "AbortError" }) : pending);
    assert.deepEqual(loaded, stop ? [] : [{ id: "a", config: { nBatch: 512 } }]);
  }
});

test("a compare pane still reading its saved settings yields to a later pick", async () => {
  const { loaded, selectModel } = modelSlot();
  const lookup = pendingLookup();
  const pending = paneLoad(selectModel, () => lookup.promise, new AbortController().signal)();
  await selectModel({ id: "b" });
  lookup.resolve(null);
  await pending;
  assert.deepEqual(loaded.map((pick) => pick.id), ["b"]);
});
