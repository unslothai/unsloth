// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

installLocalStorageFake();
register("./store-settings-resolver.mjs", import.meta.url);

const { applyQwenThinkingParams } = await import(
  "../src/features/chat/utils/qwen-params.ts"
);
const { MODEL_FAMILIES, isPresenceBumpQwen, resolveQwenThinkingParams } = await import(
  "../src/features/chat/utils/qwen-sampling-table.ts"
);
const { noteSavedSampling } = await import("../src/features/chat/lib/saved-sampling-models.ts");
const { useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);

test("Qwen3.8 reuses the Qwen3.6 sampling table in both modes", () => {
  for (const thinkingOn of [true, false]) {
    const qwen36 = resolveQwenThinkingParams(
      "unsloth/Qwen3.6-27B-GGUF",
      thinkingOn,
    );
    const qwen38 = resolveQwenThinkingParams(
      "unsloth/Qwen3.8-27B-GGUF",
      thinkingOn,
    );

    assert.deepEqual(qwen38, qwen36);
    assert.equal(qwen38?.presencePenalty, thinkingOn ? 0 : 1.5);
  }
});

test("an Ollama Qwen3.5 MLX tag gets the table by its checkpoint", () => {
  const checkpoint = "/h/.studio_links/0c918e29a9/mlx/qwen3.5-4b-mlx";
  assert.equal(resolveQwenThinkingParams(checkpoint, true)?.presencePenalty, 1.5);
});

test("the Qwen3.8 Think toggle puts the card sampling in the live chat settings", () => {
  for (const thinkingOn of [true, false]) {
    const store = useChatRuntimeStore.getState();
    useChatRuntimeStore.setState({
      params: {
        ...store.params,
        checkpoint: "unsloth/Qwen3.8-27B-GGUF",
        presencePenalty: 0.0,
      },
      activePresetSource: "builtin-default",
    });

    applyQwenThinkingParams(thinkingOn);

    assert.equal(useChatRuntimeStore.getState().params.temperature, thinkingOn ? 1 : 0.7);
    assert.equal(useChatRuntimeStore.getState().params.presencePenalty, thinkingOn ? 0 : 1.5);
  }
});

test("every status merge is wired to the active Qwen thinking table", () => {
  const source = readSrc(
    "features/chat/lib/apply-inference-status-to-store.ts",
  );
  assert.match(
    source,
    /if \(status\.inference && supportsReasoning\) \{[\s\S]*?resolveQwenThinkingParams\(\s*checkpointId,\s*reasoningAlwaysOn \|\| current\.reasoningEnabled,\s*status\.gguf_variant,\s*\)/,
  );
});

test("picker samples for the loaded quant and auto-load keeps the requested checkpoint", () => {
  assert.match(readSrc("features/chat/hooks/use-chat-model-runtime.ts"),
    /resolveQwenThinkingParams\(\s*modelId,\s*nextReasoningEnabled,\s*loadResponse\.gguf_variant \?\? ggufVariant\s*\)/,
  );
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /\.setCheckpoint\(loadedModelId, candidate\.ggufVariant \?\? undefined,/);
  assert.match(adapter, /\.setCheckpoint\(DEFAULT_CHAT_MODEL_REPO, DEFAULT_CHAT_MODEL_VARIANT,/);
});

test("Qwen3.8 does not change the generic Qwen3 presence penalty", () => {
  assert.equal(
    resolveQwenThinkingParams("unsloth/Qwen3-8B-GGUF", true)?.presencePenalty,
    undefined,
  );
});

test("Qwen4 toggles live sampling and retains small-quant overrides", () => {
  for (const variant of ["UD-Q4_K_XL", "UD-IQ1_S"]) {
    useChatRuntimeStore.setState({
      params: { ...useChatRuntimeStore.getState().params, checkpoint: "unsloth/Qwen4-35B-A3B-GGUF" },
      activeGgufVariant: variant,
      activePresetSource: "builtin-default",
      presetEditedKeys: [],
    });
    for (const thinking of [false, true]) {
      applyQwenThinkingParams(thinking);
      const { temperature, topP, minP, presencePenalty } = useChatRuntimeStore.getState().params;
      assert.deepEqual([temperature, topP, minP, presencePenalty], [
        thinking ? 1 : 0.7, thinking ? 0.95 : 0.8,
        variant === "UD-IQ1_S" ? 0.01 : 0, thinking && variant === "UD-Q4_K_XL" ? 0 : 1.5,
      ]);
    }
  }
});

test("the table gives the same values as the backend's", () => {
  const cases = new URL("../../backend/tests/fixtures/qwen_thinking_sampling.json", import.meta.url);
  for (const { model, variant, thinking, nonThinking } of JSON.parse(readFileSync(cases, "utf8"))) {
    for (const [on, expected] of [[true, thinking], [false, nonThinking]]) {
      const p = resolveQwenThinkingParams(model, on, variant);
      assert.deepEqual([p?.temperature, p?.topP, p?.topK, p?.minP, p?.presencePenalty ?? 0], expected, `${model} ${variant}`);
    }
  }
});

test("a remembered row follows the loaded quant unless the user set its values", () => {
  const model = "unsloth/Qwen3.8-27B-GGUF";
  const large = { temperature: 1, topP: 0.95, topK: 20, minP: 0, repetitionPenalty: 1, presencePenalty: 0 };
  const small = { ...large, minP: 0.01, presencePenalty: 1.5 };
  const load = (row: object, variant: string, held: string[] = []) => {
    const store = useChatRuntimeStore.getState();
    useChatRuntimeStore.setState({
      params: { ...store.params, checkpoint: "" },
      paramsByModel: { [model]: row },
      rememberParamsPerModel: true,
      activePresetSource: held.length > 0 ? "modified" : "builtin-default",
      presetEditedKeys: held as never,
    });
    store.setCheckpoint(model, variant);
    const { params, setParams } = useChatRuntimeStore.getState();
    setParams({ ...params, ...resolveQwenThinkingParams(model, true, variant) }, { fromModelDefaults: true });
    const { temperature, minP, presencePenalty } = useChatRuntimeStore.getState().params;
    return [temperature, minP, presencePenalty];
  };
  const thinkingOff = { ...large, temperature: 0.7, topP: 0.8, presencePenalty: 1.5 };
  assert.deepEqual(load(large, "UD-IQ1_S"), [1, 0.01, 1.5]);
  assert.deepEqual(load(thinkingOff, "UD-IQ1_S"), [0.7, 0.01, 1.5]);
  assert.deepEqual(load(small, "UD-IQ1_S"), [1, 0.01, 1.5]);
  assert.deepEqual(load(small, "UD-Q4_K_XL"), [1, 0, 0]);
  assert.deepEqual(load(large, "UD-Q4_K_XL"), [1, 0, 0]);
  for (const edit of [{ temperature: 0.4 }, { presencePenalty: 0.3 }, { minP: 0.05 }, { repetitionPenalty: 1.1 }]) {
    const row = { ...large, ...edit };
    assert.deepEqual(load(row, "UD-IQ1_S"), [row.temperature, row.minP, row.presencePenalty]);
  }
  assert.deepEqual(load(large, "UD-IQ1_S", ["minP", "presencePenalty"]), [1, 0, 0]);
  noteSavedSampling(model, { presencePenalty: 0 });
  assert.deepEqual(load(large, "UD-IQ1_S"), [1, 0.01, 0]);
  noteSavedSampling(model, { minP: 0.01, presencePenalty: 1.5 });
  assert.deepEqual(load(small, "UD-Q4_K_XL"), [1, 0.01, 1.5]);
  noteSavedSampling(model, undefined);
  assert.deepEqual(load(large, "UD-IQ1_S"), [1, 0, 0]);
  noteSavedSampling(model, null);
  assert.deepEqual(load(large, "UD-IQ1_S"), [1, 0.01, 1.5]);
});

test("a load that names its quant is not judged by the outgoing model's", () => {
  const model = "unsloth/Qwen3.8-27B-GGUF";
  const large = { temperature: 1, topP: 0.95, topK: 20, minP: 0, repetitionPenalty: 1, presencePenalty: 0 };
  for (const [outgoing, incoming, expected] of [["UD-IQ1_S", "UD-Q4_K_XL", [0, 0]], ["UD-Q4_K_XL", "UD-IQ1_S", [0.01, 1.5]]] as const) {
    const store = useChatRuntimeStore.getState();
    useChatRuntimeStore.setState({
      params: { ...store.params, checkpoint: "unsloth/Qwen4-35B-A3B-GGUF" },
      activeGgufVariant: outgoing,
      paramsByModel: { [model]: large },
      rememberParamsPerModel: true,
      activePresetSource: "builtin-default",
      presetEditedKeys: [],
    });
    store.setParams({ ...store.params, checkpoint: model }, { fromModelDefaults: true, ggufVariant: incoming });
    const { minP, presencePenalty } = useChatRuntimeStore.getState().params;
    assert.deepEqual([minP, presencePenalty], expected);
  }
});

test("the file name outranks the folders it sits in", () => {
  for (const path of [
    "/data/qwen3.5/Muse-Glimmer-30B-UD-Q4_K_XL.gguf",
    "C:\\models\\qwen3.5\\Muse-Glimmer-30B-UD-Q4_K_XL.gguf",
    "/data/qwen4/Muse-Glimmer-30B-GGUF/model.gguf",
  ]) {
    assert.equal(resolveQwenThinkingParams(path, true), null);
    assert.equal(isPresenceBumpQwen(path), false);
  }
  assert.deepEqual(
    resolveQwenThinkingParams("/data/Qwen3.5-9B-GGUF/model.gguf", false),
    resolveQwenThinkingParams("unsloth/Qwen3.5-9B-GGUF", false),
  );
  assert.equal(resolveQwenThinkingParams("/data/UD-IQ1_S-quants/Qwen4.gguf", true)?.minP, 0.01);
});

test("the family list matches the backend's", () => {
  const defaults = new URL("../../backend/assets/configs/inference_defaults.json", import.meta.url);
  assert.deepEqual(MODEL_FAMILIES, JSON.parse(readFileSync(defaults, "utf8")).patterns);
});
