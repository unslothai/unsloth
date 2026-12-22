// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import ts from "@typescript/typescript6";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

installLocalStorageFake();
register("./store-settings-resolver.mjs", import.meta.url);

const { useChatRuntimeStore: store } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const applier = await import("../src/features/chat/lib/apply-inference-status-to-store.ts");

const ENGINE_KEYS = [
  "loadedEngine",
  "loadedEnginePrecision",
  "loadedEngineParallelism",
  "loadedEngineLaunch",
] as const;
const engineOf = (state: ReturnType<typeof store.getState>) => ENGINE_KEYS.map((key) => state[key]);
const DEFAULT_ENGINE = engineOf(store.getInitialState());

/** Runs each store write in `file` that commits a finished load, given the names it reads. */
function loadCommits(file: string) {
  const tree = ts.createSourceFile(file, readSrc(file), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const commits: ((names: object) => void)[] = [];
  const visit = (node: ts.Node) => {
    if (
      ts.isCallExpression(node) &&
      node.expression.getText(tree) === "useChatRuntimeStore.setState" &&
      node.arguments[0].getText(tree).includes("loadedNParallel:")
    ) {
      const { outputText } = ts.transpileModule(node.getText(tree), {
        compilerOptions: { target: ts.ScriptTarget.ES2022 },
      });
      const run = new Function("scope", `with (scope) { ${outputText} }`);
      commits.push((names) => {
        const known = { ...applier, useChatRuntimeStore: store, ...names };
        // Any other local reads as a function returning nothing.
        run(
          new Proxy(known, {
            has: (target, key) => key in target || !(key in globalThis),
            get: (target, key) =>
              key === Symbol.unscopables ? undefined : (Reflect.get(target, key) ?? (() => ({}))),
          }),
        );
      });
    }
    ts.forEachChild(node, visit);
  };
  visit(tree);
  return commits;
}

test.beforeEach(() => {
  store.setState({
    loadedEngine: "vllm",
    loadedEnginePrecision: "fp8",
    loadedEngineParallelism: "pipeline",
    loadedEngineLaunch: { ...store.getInitialState().loadedEngineLaunch, engine_seed: 7 },
    activeLoadId: "/other-cache/previous",
  });
});

test("ejecting a model forgets the engine that ran it", () => {
  store.getState().clearCheckpoint();
  assert.deepEqual(engineOf(store.getState()), DEFAULT_ENGINE);
});

test("auto-load and Compare record the engine that loaded the model", () => {
  const autoLoads = loadCommits("features/chat/api/chat-adapter.ts");
  const compares = loadCommits("features/chat/shared-composer.tsx");
  assert.deepEqual([autoLoads.length, compares.length], [3, 1]);
  const resp = { model: "org/next", is_gguf: true, engine: "auto" };
  for (const commit of [...autoLoads, ...compares]) {
    store.setState({ loadedEngine: "vllm", loadedEnginePrecision: "fp8" });
    commit({ loadResp: resp, resp, sel: { id: "org/next" } });
    assert.deepEqual(engineOf(store.getState()), DEFAULT_ENGINE);
  }
});

test("a Compare load replaces the previous model's load path", () => {
  const [commit] = loadCommits("features/chat/shared-composer.tsx");
  for (const [id, loadId] of [["org/next", null], ["/models/next", "/models/next"]]) {
    const resp = { model: "org/next", is_gguf: true };
    commit({ resp, sel: { id } });
    assert.equal(store.getState().activeLoadId, loadId);
  }
});
