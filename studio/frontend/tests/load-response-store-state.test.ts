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
const { mergeBackendRecommendedInference } = await import(
  "../src/features/chat/presets/preset-policy.ts"
);
const { currentRuntimePerModelConfig } = await import(
  "../src/features/model-picker/model-config/apply-per-model-config.ts"
);

const ENGINE_KEYS = [
  "loadedEngine",
  "loadedEnginePrecision",
  "loadedEngineParallelism",
  "loadedEngineLaunch",
] as const;
const engineOf = (state: ReturnType<typeof store.getState>) => ENGINE_KEYS.map((key) => state[key]);
const DEFAULT_ENGINE = engineOf(store.getInitialState());

/** Runs each block in `file` that commits a finished load, from its first store write, given the names it reads. */
function loadCommits(file: string) {
  const tree = ts.createSourceFile(file, readSrc(file), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const commits: ((names: object) => void)[] = [];
  const visit = (node: ts.Node) => {
    if (
      ts.isCallExpression(node) &&
      node.expression.getText(tree) === "useChatRuntimeStore.setState" &&
      node.arguments[0].getText(tree).includes("loadedNParallel:")
    ) {
      let block: ts.Node = node;
      while (!(ts.isBlock(block) && block.getText(tree).includes(".setCheckpoint("))) block = block.parent;
      const steps = (block as ts.Block).statements;
      const first = steps.findIndex((step) => ts.isExpressionStatement(step) && /activeLoadId:|\.setCheckpoint\(/.test(step.getText(tree)));
      const last = steps.findIndex((step) => step.pos <= node.pos && node.end <= step.end);
      const text = steps.slice(first, last).map((step) => step.getText(tree)).join("\n");
      const { outputText } = ts.transpileModule(`${text}\n${node.getText(tree)}`, {
        compilerOptions: { target: ts.ScriptTarget.ES2022 },
      });
      const run = new Function("scope", `with (scope) { ${outputText} }`);
      commits.push((names) => {
        const known = {
          ...applier,
          mergeBackendRecommendedInference,
          withLoadRecommendedSampling: (params: object) => params,
          DEFAULT_CHAT_MODEL_REPO: "org/next",
          DEFAULT_CHAT_MODEL_VARIANT: "Q4_K_M",
          effectiveChatTemplateOverride: null,
          loadedModelId: "org/next",
          options: {},
          useChatRuntimeStore: store,
          store: store.getState(),
          ...names,
        };
        // Any other local reads as a function returning nothing.
        run(
          new Proxy(known, {
            has: (target, key) => key in target || !(key in globalThis),
            get: (target, key) =>
              key === Symbol.unscopables || key in target ? Reflect.get(target, key) : () => ({}),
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

test("Run settings show the engine an auto-load or Compare load reported", () => {
  const commits = ["api/chat-adapter.ts", "shared-composer.tsx"].flatMap((file) =>
    loadCommits(`features/chat/${file}`),
  );
  const resp = { model: "org/next", is_gguf: false, engine: "sglang", engine_seed: 3 };
  for (const commit of commits) {
    const stale = { engine: "vllm", enginePrecision: "fp8", engineSeed: 7 } as const;
    store.setState((state) => ({ params: { ...state.params, ...stale } }));
    commit({ loadResp: resp, resp, sel: { id: "org/next" } });
    const { engine, enginePrecision, engineSeed } = currentRuntimePerModelConfig();
    assert.deepEqual([engine, enginePrecision, engineSeed], ["sglang", "auto", 3]);
  }
});

test("Run settings and rollback keep the precision an auto-load or Compare load asked for", () => {
  const commits = ["api/chat-adapter.ts", "shared-composer.tsx"].flatMap((file) =>
    loadCommits(`features/chat/${file}`),
  );
  const resp = { model: "org/next", is_gguf: false, engine: "auto" };
  for (const load_in_4bit of [false, true]) {
    for (const commit of commits) {
      store.setState((state) => ({ params: { ...state.params, loadIn4bit: !load_in_4bit } }));
      const asked = { load_in_4bit };
      commit({ loadResp: resp, resp, request: asked, paneEngineFields: asked, sel: { id: "org/next" } });
      assert.equal(currentRuntimePerModelConfig().loadIn4bit, load_in_4bit);
    }
  }
});

test("a resident hydrates the 4-bit switch unless vLLM or SGLang runs it", () => {
  const hydrated = [
    { load_in_4bit: false },
    { load_in_4bit: true },
    { is_gguf: true, load_in_4bit: null },
    { engine: "vllm", load_in_4bit: false },
  ].map((status) => {
    store.setState((state) => ({ params: { ...state.params, loadIn4bit: undefined } }));
    applier.applyActiveModelStatusToStore({ active_model: "org/next", loading: [], loaded: [], ...status } as never);
    return store.getState().params.loadIn4bit;
  });
  assert.deepEqual(hydrated, [false, true, true, undefined]);
});

test("New chat keeps the load path of a Compare model", () => {
  const [commit] = loadCommits("features/chat/shared-composer.tsx");
  store.setState((state) => ({ newChatModel: { ...state.newChatModel, modelId: "" } }));
  commit({ resp: { model: "org/snap", is_gguf: true }, sel: { id: "/cache/snap" } });
  assert.equal(store.getState().newChatModel.loadId, "/cache/snap");
});

test("a Compare load replaces the previous model's load path", () => {
  const [commit] = loadCommits("features/chat/shared-composer.tsx");
  for (const [id, loadId] of [["org/next", null], ["/models/next", "/models/next"]]) {
    const resp = { model: "org/next", is_gguf: true };
    commit({ resp, sel: { id } });
    assert.equal(store.getState().activeLoadId, loadId);
  }
});

test("a background auto-load puts back every field it writes for its own model", () => {
  const restored = readSrc("features/chat/api/chat-adapter.ts")
    .split("const VISIBLE_MODEL_RUNTIME_KEYS = [")[1]
    .split("] as const")[0];
  const resp = { model: "org/next", is_gguf: true } as never;
  const written = { ...applier.loadedModelState(resp), ...applier.committedReasoningBudget(resp, null) };
  assert.deepEqual(Object.keys(written).filter((key) => !restored.includes(`"${key}"`)), []);
});
