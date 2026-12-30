// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import ts from "./helpers/typescript.mjs";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const runtimeStore = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const { useChatRuntimeStore, chatOwnedSamplingKeys } = runtimeStore;
const { reasoningEffortOnLoad } = await import(
  "../src/features/chat/provider-capabilities.ts"
);
const policy = await import("../src/features/chat/presets/preset-policy.ts");
const { resolveQwenThinkingParams } = await import(
  "../src/features/chat/utils/qwen-sampling-table.ts"
);
const queuedSettings = await import(
  "../src/features/chat/utils/queued-chat-run-settings.ts"
);
const { loadedContextFields } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);
const reasoningPin = await import(
  "../src/features/model-picker/components/model-selector/reasoning-enabled-pin.ts"
);
const { engineParamsFrom, reasoningCapsFromLoad } = await import(
  "../src/features/chat/lib/apply-inference-status-to-store.ts"
);

const GEMMA = "unsloth/gemma-4-E2B-it-GGUF";
const QWEN = "unsloth/Qwen3.5-4B-GGUF";
// Gemma 4 E2B's real load response, trimmed to what sampling reads.
const GEMMA_LOAD = {
  model: GEMMA,
  is_gguf: true,
  context_length: 131072,
  supports_reasoning: true,
  inference: {
    temperature: 1.0,
    top_p: 0.95,
    top_k: 64,
    min_p: 0.0,
    presence_penalty: 0.0,
    trust_remote_code: false,
  },
};

const source = readSrc("features/chat/api/chat-adapter.ts");
const tree = ts.createSourceFile("chat-adapter.ts", source, ts.ScriptTarget.Latest, true);

function compile(code: string, scope: Record<string, unknown>): unknown {
  const { outputText } = ts.transpileModule(code, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  });
  return new Function(...Object.keys(scope), outputText)(...Object.values(scope));
}

function topLevelFunction(name: string): ts.FunctionDeclaration | undefined {
  return tree.statements.find(
    (node): node is ts.FunctionDeclaration =>
      ts.isFunctionDeclaration(node) && node.name?.text === name,
  );
}

function descendants(root: ts.Node, match: (node: ts.Node) => boolean): ts.Node[] {
  const found: ts.Node[] = [];
  const visit = (node: ts.Node) => {
    if (match(node)) found.push(node);
    ts.forEachChild(node, visit);
  };
  visit(root);
  return found;
}

const helper = topLevelFunction("withLoadRecommendedSampling");
const withLoadRecommendedSampling = helper
  ? compile(`${helper.getText(tree)}\nreturn withLoadRecommendedSampling;`, {
      useChatRuntimeStore,
      mergeBackendRecommendedInference: policy.mergeBackendRecommendedInference,
      recommendedValuesForPick: policy.recommendedValuesForPick,
      resolveQwenThinkingParams,
      loadedContextFields,
    })
  : undefined;

const resolver = topLevelFunction("autoLoadReasoningEnabled");
const autoLoadReasoningEnabled = resolver
  ? compile(`${resolver.getText(tree)}\nreturn autoLoadReasoningEnabled;`, {
      ...reasoningPin,
      reasoningCapsFromLoad,
    })
  : undefined;

const cascade = topLevelFunction("autoLoadSmallestModel");
assert.ok(cascade, "autoLoadSmallestModel is no longer defined");
const commitCalls = descendants(
  cascade,
  (node) =>
    ts.isCallExpression(node) &&
    node.expression.getText(tree) === "applyAutoLoadRuntimeState",
);
const commits = commitCalls.map((call) => {
  const writes = descendants(
    call,
    (node) =>
      ts.isCallExpression(node) && node.expression.getText(tree) === "store.setParams",
  );
  assert.equal(writes.length, 1, "each auto-load commit writes params once");
  return writes[0].getText(tree);
});
assert.equal(commits.length, 2, "the cached-model and bundled-default auto-loads");

const thinkWrites = commitCalls.map((call) => {
  const writes = descendants(
    call,
    (node) =>
      (ts.isPropertyAssignment(node) || ts.isShorthandPropertyAssignment(node)) &&
      node.name.getText(tree) === "reasoningEnabled",
  ).map((node) => {
    if (ts.isPropertyAssignment(node)) return node.initializer.getText(tree);
    const decl = descendants(
      call,
      (d) => ts.isVariableDeclaration(d) && d.name.getText(tree) === "reasoningEnabled",
    )[0] as ts.VariableDeclaration;
    return decl.initializer!.getText(tree);
  });
  assert.ok(writes.length > 0, "each auto-load commit sets reasoningEnabled");
  return writes;
});
assert.equal(thinkWrites.flat().length, 3, "the GGUF, non-GGUF and bundled-default commits");

const live = useChatRuntimeStore.getState;

function thinkOnAutoLoad(
  index: number,
  modelId: string,
  response: object,
  catalogId = modelId,
  loadPath = modelId,
): boolean[] {
  return thinkWrites[index].map(
    (expr) =>
      compile(`return ${expr};`, {
        loadResp: response,
        loadedModelId: modelId,
        modelPath: loadPath,
        candidate: { id: catalogId },
        DEFAULT_CHAT_MODEL_REPO: modelId,
        options: undefined,
        autoLoadReasoningEnabled,
      }) as boolean,
  );
}

function autoLoad(commit: string, modelId: string, response: object): boolean {
  const reasoningEnabled = thinkOnAutoLoad(commits.indexOf(commit), modelId, response)[0];
  live().setCheckpoint(modelId, "UD-Q4_K_XL", { trackQueuedSettings: true });
  compile(`return ${commit};`, {
    reasoningEnabled,
    store: live(),
    loadResp: response,
    loadedModelId: modelId,
    candidate: { kind: "gguf" },
    loadedWindow: null,
    options: undefined,
    DEFAULT_CHAT_MODEL_REPO: modelId,
    withLoadRecommendedSampling,
    localMaxTokensCeiling: policy.localMaxTokensCeiling,
    unreportedWindowMaxTokens: policy.unreportedWindowMaxTokens,
    replayMaxTokensCap: policy.replayMaxTokensCap,
    engineParamsFrom,
    request: { load_in_4bit: true },
    loadedContextFields,
  });
  return reasoningEnabled;
}

function sampling() {
  const { temperature, topP, topK, minP, presencePenalty } = live().params;
  return { temperature, topP, topK, minP, presencePenalty };
}

const QWEN_LOAD = {
  ...GEMMA_LOAD,
  model: QWEN,
  inference: { temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0 },
};
const QWEN_NO_THINKING = { temperature: 0.7, topP: 0.8, topK: 20, minP: 0, presencePenalty: 1.5 };

const GEMMA_RECOMMENDED = {
  temperature: 1,
  topP: 0.95,
  topK: 64,
  minP: 0,
  presencePenalty: 0,
};

test.before(async () => {
  settingsHttp.settings = {};
  await live().hydratePersistedSettings();
  assert.equal(live().settingsHydrated, true);
});

test.beforeEach(() => {
  for (const key of [...localStorageFake.keys()]) {
    if (key.startsWith("unsloth_model_reasoning_enabled::")) localStorageFake.delete(key);
  }
  live().setActiveThreadId(null);
  live().applyThreadScopedSettings(null, null);
  live().clearCheckpoint();
  useChatRuntimeStore.setState({ paramsByModel: {} });
  live().setParams(
    policy.applyPresetForProvider(live().params, policy.BUILTIN_PRESETS[0], null),
    { minPChoiceEdited: true, fromPreset: true, pinsSampling: false },
  );
  live().setActivePreset("Default");
  live().setActivePresetSource("builtin-default");
});

test("each auto-load marks its Think mode as load-established, like a pick", () => {
  // Otherwise the Qwen defaults migration falls back to the global Think flag.
  const marks = commitCalls.map((call) =>
    descendants(
      call,
      (node) =>
        ts.isCallExpression(node) &&
        node.expression.getText(tree) === "noteLoadedModelReasoningMode",
    ).map((node) => (node as ts.CallExpression).arguments.map((arg) => arg.getText(tree))),
  );
  assert.deepEqual(marks, [
    [["loadedModelId", "reasoningEnabled", "true"]],
    [["DEFAULT_CHAT_MODEL_REPO", "reasoningEnabled", "true"]],
  ]);
});

test("a cached snapshot inherits the catalog Think pin unless the path has its own pin", () => {
  const snapshot = "/cache/models--unsloth--Qwen3.5-4B-GGUF/snapshots/abc";
  const load = { ...QWEN_LOAD, model: snapshot };
  reasoningPin.persistReasoningEnabled(QWEN, true);
  assert.deepEqual(thinkOnAutoLoad(0, snapshot, load, QWEN), [true, true]);
  reasoningPin.persistReasoningEnabled(snapshot, false);
  assert.deepEqual(thinkOnAutoLoad(0, snapshot, load, QWEN), [false, false]);
});

test("the pin on the loaded path outranks one on the id the backend reports", () => {
  const path = "/models/qwen35-4b";
  reasoningPin.persistReasoningEnabled(QWEN, true);
  reasoningPin.persistReasoningEnabled(path, false);
  assert.deepEqual(thinkOnAutoLoad(0, QWEN, QWEN_LOAD, QWEN, path), [false, false]);
});

for (const [index, path] of ["a cached model", "the bundled default"].entries()) {
  test(`auto-loading ${path} on Default runs at its recommended sampling`, () => {
    assert.equal(live().params.temperature, 0.6);
    autoLoad(commits[index], GEMMA, GEMMA_LOAD);
    assert.equal(live().params.checkpoint, GEMMA);
    assert.deepEqual(sampling(), GEMMA_RECOMMENDED);
  });

  test(`auto-loading ${path} keeps a Run settings edit made before the send`, () => {
    live().setActivePresetSource("modified", "temperature");
    live().setParams({ ...live().params, temperature: 0.27 });
    autoLoad(commits[index], GEMMA, GEMMA_LOAD);
    assert.deepEqual(sampling(), { ...GEMMA_RECOMMENDED, temperature: 0.27 });
  });

  test(`auto-loading ${path} keeps the open chat's own sampling edit`, () => {
    live().setActiveThreadId("first-chat");
    live().applyThreadScopedSettings("first-chat", { temperature: 0.27 });
    assert.equal(live().params.temperature, 0.27);
    autoLoad(commits[index], GEMMA, GEMMA_LOAD);
    assert.deepEqual(sampling(), { ...GEMMA_RECOMMENDED, temperature: 0.27 });
  });

  test(`auto-loading ${path} keeps sampling remembered for that model`, () => {
    live().setRememberedParamsForModel(GEMMA, { topK: 7 });
    autoLoad(commits[index], GEMMA, GEMMA_LOAD);
    assert.deepEqual(sampling(), { ...GEMMA_RECOMMENDED, topK: 7 });
  });

  function assertQwenThinking(model: string) {
    const load = { ...QWEN_LOAD, model };
    assert.deepEqual(thinkOnAutoLoad(index, model, load), thinkWrites[index].map(() => true));
    autoLoad(commits[index], model, load);
    assert.deepEqual(sampling(), {
      temperature: 1,
      topP: 0.95,
      topK: 20,
      minP: 0,
      presencePenalty: 1.5,
    });
  }

  test(`auto-loading ${path} applies the Qwen thinking table like a pick`, () => {
    assertQwenThinking("unsloth/Qwen3.5-27B-GGUF");
  });

  test(`auto-loading ${path} starts a small Qwen3.5 with Think off like a pick`, () => {
    assert.deepEqual(thinkOnAutoLoad(index, QWEN, QWEN_LOAD), thinkWrites[index].map(() => false));
    autoLoad(commits[index], QWEN, QWEN_LOAD);
    assert.deepEqual(sampling(), QWEN_NO_THINKING);
  });

  test(`auto-loading ${path} keeps Think off for a model it was turned off on`, () => {
    const model = "unsloth/Qwen3-0.6B-GGUF";
    localStorageFake.set(`unsloth_model_reasoning_enabled::${model}`, "false");
    assert.deepEqual(
      thinkOnAutoLoad(index, model, { ...QWEN_LOAD, model }),
      thinkWrites[index].map(() => false),
    );
    autoLoad(commits[index], model, { ...QWEN_LOAD, model });
    assert.deepEqual(sampling(), { ...QWEN_NO_THINKING, presencePenalty: 0 });
  });

  test(`auto-loading ${path} keeps Think on for a small Qwen3.5 it was turned on for`, () => {
    localStorageFake.set(`unsloth_model_reasoning_enabled::${QWEN}`, "true");
    assertQwenThinking(QWEN);
  });

  test(`auto-loading ${path} thinks by default on a model with no pin`, () => {
    assert.deepEqual(thinkOnAutoLoad(index, GEMMA, GEMMA_LOAD), thinkWrites[index].map(() => true));
  });

  test(`auto-loading ${path} keeps Think off on a model without thinking, whatever its pin`, () => {
    localStorageFake.set(`unsloth_model_reasoning_enabled::${GEMMA}`, "true");
    assert.deepEqual(
      thinkOnAutoLoad(index, GEMMA, { ...GEMMA_LOAD, supports_reasoning: false }),
      thinkWrites[index].map(() => false),
    );
  });

  test(`auto-loading ${path} samples for the loaded Qwen4 quant`, () => {
    const model = "unsloth/Qwen4-35B-A3B-GGUF";
    autoLoad(commits[index], model, {
      ...GEMMA_LOAD, model, gguf_variant: "UD-IQ1_S",
      inference: { ...GEMMA_LOAD.inference, min_p: 0.01, presence_penalty: 1.5 },
    });
    assert.deepEqual([sampling().minP, sampling().presencePenalty], [0.01, 1.5]);
  });
}

test("a send queued before the model resolved takes the loaded model's sampling", () => {
  autoLoad(commits[1], GEMMA, GEMMA_LOAD);
  const runtime = queuedRuntimeFromStore();
  assert.deepEqual(
    runtime.sampling && {
      temperature: runtime.sampling.temperature,
      topP: runtime.sampling.topP,
      topK: runtime.sampling.topK,
      minP: runtime.sampling.minP,
      presencePenalty: runtime.sampling.presencePenalty,
    },
    GEMMA_RECOMMENDED,
  );
  assert.equal(runtime.sampling?.maxTokens, live().params.maxTokens);

  const emptySnapshotParams = descendants(
    tree,
    (node) =>
      ts.isObjectLiteralExpression(node) &&
      node.properties.some((p) => p.getText(tree) === "...queuedRunSettings.params") &&
      !node.properties.some((p) => p.getText(tree) === "...queuedRunSettings"),
  ).map((node) => node.getText(tree));
  // Each site checks its own run's runtime: the research handoff can start after the chat moved on.
  assert.deepEqual(
    emptySnapshotParams
      .map(
        (params) =>
          params.match(
            /\.\.\.queuedRunSettings\.params,\s*\.\.\.queuedEmptyModelSampling\((\w+)\),\s*checkpoint:/,
          )?.[1],
      )
      .sort(),
    ["liveRuntime", "sendTimeRuntime"],
  );
});

function queuedRuntimeFromStore(): { sampling?: Record<string, number> } {
  const resolved = topLevelFunction("queuedResolvedModelFromStore");
  assert.ok(resolved, "queuedResolvedModelFromStore is no longer defined");
  return compile(
    `${resolved.getText(tree)}\nreturn queuedResolvedModelFromStore(state);`,
    {
      state: live(),
      RECOMMENDED_SAMPLING_KEYS: policy.RECOMMENDED_SAMPLING_KEYS,
      recommendedValuesForPick: policy.recommendedValuesForPick,
      chatOwnedSamplingKeys,
      loadedModelParams: runtimeStore.loadedModelParams,
    },
  ) as { sampling?: Record<string, number> };
}

test("the load's captured sampling leaves out keys the user owns", () => {
  autoLoad(commits[1], GEMMA, GEMMA_LOAD);
  live().setActivePresetSource("modified", "temperature");
  live().setParams({ ...live().params, temperature: 0.93 });
  const runtime = queuedRuntimeFromStore();
  assert.equal(runtime.sampling?.temperature, undefined);
  assert.equal(runtime.sampling?.topK, 64);

  live().setActivePresetSource("custom");
  assert.equal(queuedRuntimeFromStore().sampling, undefined);
});

const queuedSamplingDecl = descendants(
  tree,
  (node) =>
    ts.isVariableDeclaration(node) && node.name.getText(tree) === "queuedEmptyModelSampling",
)[0] as ts.VariableDeclaration | undefined;

function queuedLoadSampling({
  queuedThread = "chat-a",
  liveThread = "chat-a",
  capturedThread = "chat-a",
  presetSource = "builtin-default",
  editedKeys = [] as string[],
  chatOwnedKeys = [] as string[],
  sampling = { temperature: 1, topK: 64 } as Record<string, number>,
} = {}): Record<string, number> | undefined {
  assert.ok(queuedSamplingDecl?.initializer, "queuedEmptyModelSampling is no longer defined");
  const fn = compile(`return ${queuedSamplingDecl.initializer.getText(tree)};`, {
    queuedRunSettings: {
      params: {},
      activePresetSource: presetSource,
      presetEditedKeys: editedKeys,
      chatOwnedSamplingKeys: chatOwnedKeys,
    },
    resolvedThreadId: queuedThread,
    queuedEmptyModelRuntime: { sampling, samplingThreadId: capturedThread },
    recommendedValuesForPick: policy.recommendedValuesForPick,
    resolveQwenThinkingParams,
  }) as (live: object) => Record<string, number> | undefined;
  return fn({ activeThreadId: liveThread, threadScopedSettingsPending: false });
}

test("a queued send never takes another chat's sampling", () => {
  assert.deepEqual(queuedLoadSampling(), { temperature: 1, topK: 64 });
  assert.equal(queuedLoadSampling({ liveThread: "chat-b", capturedThread: "chat-b" }), undefined);
  assert.equal(queuedLoadSampling({ capturedThread: "chat-b" }), undefined);
});

test("a queued send keeps the sampling it owned when the preset changes before the load", () => {
  assert.equal(queuedLoadSampling({ presetSource: "custom" }), undefined);
  assert.deepEqual(
    queuedLoadSampling({ presetSource: "modified", editedKeys: ["temperature"] }),
    { topK: 64 },
  );

  live().setActivePresetSource("modified", "temperature");
  const { snapshotQueuedChatRunSettings } = queuedSettings;
  const snapshot = snapshotQueuedChatRunSettings(live(), { deferModelResolution: true });
  live().setActivePresetSource("builtin-default");
  assert.equal(snapshot.activePresetSource, "modified");
  assert.deepEqual(snapshot.presetEditedKeys, ["temperature"]);
});

test("a queued send keeps the chat's own sampling when Default is reapplied before the load", () => {
  live().setActiveThreadId("chat-a");
  live().applyThreadScopedSettings("chat-a", { temperature: 0.27 });
  const snapshot = queuedSettings.snapshotQueuedChatRunSettings(live(), {
    deferModelResolution: true,
    chatOwnedSamplingKeys: chatOwnedSamplingKeys(),
  });
  assert.equal(snapshot.activePresetSource, "builtin-default");
  assert.deepEqual(snapshot.chatOwnedSamplingKeys, ["temperature"]);
  assert.deepEqual(
    queuedLoadSampling({
      chatOwnedKeys: snapshot.chatOwnedSamplingKeys,
      sampling: { temperature: 0.6, topK: 64 },
    }),
    { topK: 64 },
  );

  live().setActiveThreadId(null);
  live().applyThreadScopedSettings(null, null);
  assert.deepEqual(chatOwnedSamplingKeys(), []);

  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(
    thread,
    /snapshotQueuedChatRunSettings\(\s*withChatMaxTokens\(chatStateAtQueueStart, [^)]*\),\s*\{[^}]*chatOwnedSamplingKeys: chatOwnedSamplingKeys\(\)/,
  );
});

function sentForQueuedSend(
  threadId: string,
  modelId = GEMMA,
  load: Omit<typeof GEMMA_LOAD, "inference"> & { inference: Record<string, unknown> } = GEMMA_LOAD,
  reasoningAlwaysOn = false,
  beforeLoad = () => {},
): Record<string, unknown> {
  const queued = queuedSettings.snapshotQueuedChatRunSettings(live(), {
    deferModelResolution: true,
    chatOwnedSamplingKeys: chatOwnedSamplingKeys(),
  });
  beforeLoad();
  const reasoningEnabled = autoLoad(commits[1], modelId, load);
  useChatRuntimeStore.setState({
    supportsReasoning: load.supports_reasoning,
    reasoningEnabled,
    reasoningAlwaysOn,
  });
  assert.ok(queuedSamplingDecl?.initializer, "queuedEmptyModelSampling is no longer defined");
  const overlay = compile(`return ${queuedSamplingDecl.initializer.getText(tree)};`, {
    queuedRunSettings: queued,
    resolvedThreadId: threadId,
    queuedEmptyModelRuntime: queuedRuntimeFromStore(),
    recommendedValuesForPick: policy.recommendedValuesForPick,
    resolveQwenThinkingParams,
  }) as (live: object) => Record<string, unknown> | undefined;
  return { ...queued.params, ...overlay(live()) };
}

test("a send queued while the auto-load runs is sent at the loaded model's sampling", () => {
  live().setActiveThreadId("chat-a");
  live().applyThreadScopedSettings("chat-a", null);
  const sent = sentForQueuedSend("chat-a");
  assert.equal(sent.temperature, 1);
  assert.equal(sent.topK, 64);
});

test("a send queued after a Run settings edit keeps the edit and takes the rest from the load", () => {
  live().setActiveThreadId("chat-a");
  live().applyThreadScopedSettings("chat-a", null);
  live().setActivePresetSource("modified", "temperature");
  live().setParams({ ...live().params, temperature: 0.27 });
  const sent = sentForQueuedSend("chat-a");
  assert.equal(sent.temperature, 0.27);
  assert.equal(sent.topK, 64);
});

test("a send queued from a chat with its own sampling keeps it and takes the rest from the load", () => {
  live().setActiveThreadId("chat-a");
  live().applyThreadScopedSettings("chat-a", { temperature: 0.27 });
  const sent = sentForQueuedSend("chat-a");
  assert.equal(sent.temperature, 0.27);
  assert.equal(sent.topK, 64);
});

test("a send queued with thinking off gets the loaded Qwen's thinking-off sampling", () => {
  live().setActiveThreadId("chat-a");
  live().applyThreadScopedSettings("chat-a", null);
  useChatRuntimeStore.setState({ reasoningEnabled: false });
  const qwen = "unsloth/Qwen3-8B-GGUF";
  const sent = sentForQueuedSend("chat-a", qwen, {
    ...GEMMA_LOAD,
    model: qwen,
    inference: { temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0 },
  });
  assert.equal(sent.temperature, 0.7);
  assert.equal(sent.topP, 0.8);
  assert.equal(sent.topK, 20);
});

test("a send queued in the loaded Qwen's own thinking mode keeps its remembered sampling", () => {
  live().setActiveThreadId("chat-a");
  live().applyThreadScopedSettings("chat-a", null);
  useChatRuntimeStore.setState({ reasoningEnabled: true });
  const qwen = "unsloth/Qwen3-8B-GGUF";
  live().setRememberedParamsForModel(qwen, { temperature: 0.7 });
  const sent = sentForQueuedSend("chat-a", qwen, {
    ...GEMMA_LOAD,
    model: qwen,
    inference: { temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0 },
  });
  assert.equal(sent.temperature, 0.7);
});

test("a thinking-only Qwen keeps its thinking sampling for a send queued with thinking off", () => {
  live().setActiveThreadId("chat-a");
  live().applyThreadScopedSettings("chat-a", null);
  useChatRuntimeStore.setState({ reasoningEnabled: false });
  const qwen = "unsloth/Qwen3-4B-Thinking-2507-GGUF";
  const load = {
    ...GEMMA_LOAD,
    model: qwen,
    inference: { temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0 },
  };
  const sent = sentForQueuedSend("chat-a", qwen, load, true);
  assert.equal(sent.temperature, 0.6);
  assert.equal(sent.topP, 0.95);
});

test("a Qwen without a thinking switch keeps its load sampling for a send queued with thinking on", () => {
  live().setActiveThreadId("chat-a");
  live().applyThreadScopedSettings("chat-a", null);
  useChatRuntimeStore.setState({ reasoningEnabled: true });
  const qwen = "unsloth/Qwen3-4B-Instruct-2507-GGUF";
  const sent = sentForQueuedSend("chat-a", qwen, {
    ...GEMMA_LOAD,
    model: qwen,
    supports_reasoning: false,
    inference: { temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0 },
  });
  assert.equal(sent.temperature, 0.7);
  assert.equal(sent.topP, 0.8);
});

test("a mode switch keeps sampling remembered for the loaded Qwen", () => {
  live().setActiveThreadId("chat-a");
  live().applyThreadScopedSettings("chat-a", null);
  useChatRuntimeStore.setState({ reasoningEnabled: false });
  const qwen = "unsloth/Qwen3-8B-GGUF";
  live().setRememberedParamsForModel(qwen, { topK: 7 });
  const sent = sentForQueuedSend("chat-a", qwen, {
    ...GEMMA_LOAD,
    model: qwen,
    inference: { temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0 },
  });
  assert.equal(sent.temperature, 0.7);
  assert.equal(sent.topK, 7);
});

test("a chat edit made after queueing does not reach the queued send", () => {
  live().setActiveThreadId("chat-a");
  live().applyThreadScopedSettings("chat-a", null);
  const queuedTemperature = live().params.temperature;
  const sent = sentForQueuedSend("chat-a", GEMMA, GEMMA_LOAD, false, () => {
    live().applyThreadScopedSettings("chat-a", { temperature: 0.33 });
  });
  assert.equal(sent.temperature, queuedTemperature);
  assert.equal(sent.topK, 64);
});

const effortResolver = topLevelFunction("autoLoadReasoningEffort");
const autoLoadReasoningEffort = effortResolver
  ? compile(`${effortResolver.getText(tree)}\nreturn autoLoadReasoningEffort;`, {
      ...runtimeStore,
      ...reasoningPin,
      reasoningCapsFromLoad,
      reasoningEffortOnLoad,
    })
  : undefined;

/** The level each auto-load commit sets. */
function effortsOnAutoLoad(modelId: string, modelDefault: string | null): unknown[] {
  const loadResp = {
    model: modelId,
    reasoning_style: "enable_thinking_effort",
    reasoning_effort_levels: ["low", "medium", "high"],
    reasoning_effort_default: modelDefault,
  };
  return commitCalls.flatMap((call) =>
    descendants(
      call,
      (node) => ts.isPropertyAssignment(node) && node.name.getText(tree) === "reasoningEffort",
    ).map((node) =>
      compile(`return ${(node as ts.PropertyAssignment).initializer.getText(tree)};`, {
        loadResp,
        loadedModelId: modelId,
        modelPath: modelId,
        candidate: { id: modelId },
        DEFAULT_CHAT_MODEL_REPO: modelId,
        autoLoadReasoningEffort,
      }),
    ),
  );
}

test("auto-loading a model runs at the effort picked for it, else at its own default", () => {
  const qwen38 = "unsloth/Qwen3.8-27B-GGUF";
  const muse = "unsloth/Muse-Glimmer-1.5-30B-GGUF";
  const all = (level: string) => [level, level, level];
  const newChat = (id: string) => {
    live().setActiveThreadId(id);
    live().applyThreadScopedSettings(id, null);
  };
  assert.deepEqual(effortsOnAutoLoad(qwen38, "high"), all("high"), "nothing picked yet");
  live().setCheckpoint(muse, null);
  live().setReasoningEffort("low");
  live().clearCheckpoint();
  newChat("effort-1");
  assert.deepEqual(effortsOnAutoLoad(qwen38, "high"), all("high"), "Low was picked for Muse");
  assert.deepEqual(effortsOnAutoLoad(muse, null), all("low"));

  live().setActiveThreadId(null);
  live().applyThreadScopedSettings(null, null);
  live().setCheckpoint(qwen38, null);
  live().setReasoningEffort("medium");
  live().setCheckpoint(muse, null);
  live().setReasoningEffort("low");
  live().clearCheckpoint();
  newChat("effort-2");
  assert.deepEqual(effortsOnAutoLoad(qwen38, "high"), all("medium"), "its own pick");

  live().setActiveThreadId("effort-3");
  live().applyThreadScopedSettings("effort-3", { reasoningEffort: "high" });
  assert.deepEqual(effortsOnAutoLoad(muse, null), all("high"), "the chat's own level");

  live().setActiveThreadId("effort-4");
  live().applyThreadScopedSettings("effort-4", { reasoningEffort: "low" });
  assert.equal(runtimeStore.threadScopedDefault("reasoningEffort"), "low");
  assert.deepEqual(effortsOnAutoLoad(qwen38, "high"), all("low"), "its own level equals the installation's");

  newChat("effort-5");
  live().setReasoningEffort("high");
  assert.deepEqual(effortsOnAutoLoad(qwen38, "high"), all("high"), "picked in this chat");
});
