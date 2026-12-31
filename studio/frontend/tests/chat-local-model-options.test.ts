// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { chatLocalModelOptions } =
  await import("../src/features/chat/local-model-options.ts");

const { localGgufKindFor } =
  await import("../src/features/model-picker/components/model-selector/local-gguf-policy.ts");

const { audioPickIsRoutable, audioPipelineTagFor } =
  await import("../src/features/model-picker/components/model-selector/audio-picker-policy.ts");

function row(over: Record<string, unknown> = {}) {
  return {
    id: "/models/demo",
    // biome-ignore lint/style/useNamingConvention: API schema
    display_name: "demo",
    path: "/models/demo",
    source: "models_dir",
    // biome-ignore lint/style/useNamingConvention: API schema
    updated_at: 1,
    ...over,
  } as never;
}

test("Ollama rows are offered under their own label", () => {
  // `ollama-manifest:` ids are loadable as-is via materialize_ollama_model_ref.
  const options = chatLocalModelOptions([
    row({
      id: "ollama-manifest:%2Fhome%2Fu%2F.ollama%2Fmanifests%2Fllama3",
      display_name: "llama3-GGUF-q4",
      source: "ollama",
      model_format: "gguf",
    }),
  ]);
  assert.equal(options.length, 1);
  const option = options[0];
  assert.ok(option);
  assert.equal(option.name, "llama3-GGUF-q4");
  assert.equal(option.baseModel, "Ollama");
  assert.equal(option.isGguf, true);
  assert.equal(option.isDirectGguf, true);
  assert.equal(localGgufKindFor(option, true), "direct");
});

test("an Ollama MLX tag is offered as a checkpoint, not a GGUF file", () => {
  const [option] = chatLocalModelOptions([
    row({
      id: "/home/u/.ollama/models/.studio_links/0c918e29a9/mlx/gemma4-e4b-mlx",
      path: "/home/u/.ollama/models/manifests/registry.ollama.ai/library/gemma4/e4b-mlx",
      source: "ollama",
      model_format: "safetensors",
    }),
  ]);
  assert.ok(option);
  assert.equal(option.isDirectGguf, undefined);
  assert.equal(option.isGguf, undefined);
});

test("Hermes downloads are offered under their own label", () => {
  const options = chatLocalModelOptions([
    row({
      id: "/home/u/.hermes/models/Qwen3.8-27B-UD-Q4_K_M.gguf",
      path: "/home/u/.hermes/models/Qwen3.8-27B-UD-Q4_K_M.gguf",
      display_name: "Qwen3.8-27B-UD-Q4_K_M",
      source: "hermes",
      model_format: "gguf",
    }),
  ]);
  assert.equal(options.length, 1);
  const option = options[0];
  assert.ok(option);
  assert.equal(option.name, "Qwen3.8-27B-UD-Q4_K_M");
  assert.equal(option.baseModel, "Hermes");
  assert.equal(option.isGguf, true);
  assert.equal(option.isDirectGguf, true);
});

test("a directory with two weight formats yields one option per load id", () => {
  // The inventory keys on (format, path), so one id can arrive as two rows.
  const options = chatLocalModelOptions([
    row({ model_format: "gguf", inventory_id: "models_dir:gguf:/models/demo" }),
    row({
      model_format: "safetensors",
      inventory_id: "models_dir:safetensors:/models/demo",
    }),
  ]);
  assert.equal(options.length, 1);
  const option = options[0];
  assert.ok(option);
  assert.equal(option.id, "/models/demo");
  assert.equal(option.isDirectGguf, undefined);
  assert.equal(localGgufKindFor(option, false), null);
  assert.equal(localGgufKindFor(option, true), "variants");
});

test("hf_cache rows stay out of the local list", () => {
  assert.deepEqual(chatLocalModelOptions([row({ source: "hf_cache" })]), []);
  assert.deepEqual(
    chatLocalModelOptions([
      snapshot("/hub/models--org--a/snapshots/1", { active_cache: true }),
      snapshot("/hub/models--org--b/snapshots/1", { active_cache: null }),
    ]),
    [],
  );
});

function snapshot(id: string, over: Record<string, unknown> = {}) {
  return row({
    id,
    path: id,
    source: "hf_cache",
    active_cache: false,
    model_format: "safetensors",
    ...over,
  });
}

test("snapshots in a custom folder are listed once, under Custom Folders, with their format", () => {
  const id = String.raw`E:\models\hub\models--org--Foo-GGUF\snapshots\abc`;
  const gguf = { model_id: "org/Foo-GGUF", model_format: "gguf" };
  const options = chatLocalModelOptions([
    snapshot(id, gguf),
    snapshot("e:/models/hub/models--org--Foo-GGUF/snapshots/abc/", gguf),
    snapshot("/hub/models--org--Bar/snapshots/1", { format_variant: "bf16" }),
    snapshot("/hub/models--org--Bar/snapshots/2/4bit", {
      capabilities: { can_chat: true, requires_variant: true },
    }),
    snapshot("/hub/models--org--bar/snapshots/1"),
  ]);
  assert.deepEqual(
    options.map((o) => [o.id, o.modelFormat, o.isGguf, o.formatVariant, o.requiresVariant]),
    [
      [id, "gguf", true, undefined, undefined],
      ["/hub/models--org--Bar/snapshots/1", "safetensors", undefined, "bf16", undefined],
      ["/hub/models--org--Bar/snapshots/2/4bit", "safetensors", undefined, undefined, true],
      ["/hub/models--org--bar/snapshots/1", "safetensors", undefined, undefined, undefined],
    ],
  );
  const [first] = options;
  assert.equal(first?.baseModel, "Custom Folders");
  assert.equal(first?.localSource, "hf_cache");
  assert.equal(first?.modelId, "org/Foo-GGUF");
  assert.equal(first?.snapshotPath, id);
  assert.equal(localGgufKindFor(first, true), "variants");
});

test("snapshots that cannot chat are left out, except audio; other sources are listed as before", () => {
  const cannotChat = { capabilities: { can_chat: false } };
  const speech = { ...cannotChat, task: "text-to-speech", audio_type: "snac" };
  const left = [
    cannotChat,
    { companion_prefetch: true },
    { partial: true },
    { task: "text-to-image" },
    { task: "feature-extraction" },
    { task: "automatic-speech-recognition" },
    { id: "org/not-a-path", path: "org/not-a-path" },
  ].map((over, n) => snapshot(`/hub/models--org--m${n}/snapshots/1`, over));
  const options = chatLocalModelOptions([
    ...left,
    row({ id: "/models/bge", path: "/models/bge", ...cannotChat }),
    row({ id: "/models/tts", path: "/models/tts", source: "custom", ...speech }),
    snapshot("/hub/models--org--tts/snapshots/1", speech),
  ]);
  assert.deepEqual(
    options.map((option) => [option.id, option.audioType]),
    [
      ["/models/bge", undefined],
      ["/models/tts", "snac"],
      ["/hub/models--org--tts/snapshots/1", "snac"],
    ],
  );
  const speechSnapshot = options[2];
  const task = audioPipelineTagFor(speechSnapshot?.audioType, true, false);
  assert.equal(task, "text-to-speech");
  assert.equal(
    audioPickIsRoutable({
      id: speechSnapshot?.id ?? "",
      task,
      isGguf: false,
      isCurated: false,
      isLocalCheckpoint: true,
      audioType: speechSnapshot?.audioType,
    }),
    true,
  );
});

test("LM Studio rows use the model name without the publisher folder", () => {
  const modelPath = "N:\\AI Models\\Qwen\\Qwen3.6-40B-Deck-Opus";
  const options = chatLocalModelOptions([
    row({
      id: modelPath,
      source: "lmstudio",
      model_id: "Qwen/Qwen3.6-40B-Deck-Opus",
      display_name: "Qwen3.6-40B-Deck-Opus",
    }),
  ]);
  assert.equal(options[0]?.id, modelPath);
  assert.equal(options[0]?.name, "Qwen3.6-40B-Deck-Opus");
  assert.equal(options[0]?.baseModel, "LM Studio");
});

test("custom and models_dir rows keep the labels the picker groups on", () => {
  const options = chatLocalModelOptions([
    row({ id: "/torn", source: "custom", model_format: "gguf", partial: true }),
    row({ id: "/a", source: "custom" }),
    row({ id: "/b", source: "models_dir" }),
  ]);
  assert.deepEqual(
    options.map((o) => o.baseModel),
    ["Custom Folders", "Local models"],
  );
});

test("an oMLX row is offered and labelled oMLX", () => {
  const options = chatLocalModelOptions([
    row({
      id: "/Users/u/.omlx/models/mlx-community/Qwen3.8-27B-4bit",
      path: "/Users/u/.omlx/models/mlx-community/Qwen3.8-27B-4bit",
      display_name: "Qwen3.8-27B-4bit",
      source: "omlx",
      model_format: "safetensors",
    }),
  ]);
  assert.equal(options.length, 1);
  assert.equal(options[0].baseModel, "oMLX");
});

test("image and video checkpoints stay out of chat, and speech rows carry their audio type", () => {
  const options = chatLocalModelOptions([
    row({ id: "/models/flux", task: "text-to-image" }),
    row({ id: "/models/wan", task: "text-to-video" }),
    // biome-ignore lint/style/useNamingConvention: API schema
    row({ id: "/models/tts", task: "text-to-speech", audio_type: "csm" }),
    row({ id: "/models/chat", task: "text-generation" }),
  ]);
  assert.deepEqual(
    options.map((option) => option.id),
    ["/models/tts", "/models/chat"],
  );
  assert.equal(options[0]?.audioType, "csm");
  assert.equal(options[1]?.audioType, undefined);
});

test("a GGUF directory without gguf in its name is still offered as GGUF", () => {
  const [dir, plain] = chatLocalModelOptions([
    // biome-ignore lint/style/useNamingConvention: API schema
    row({ id: "/models/llama", path: "/models/llama", model_format: "gguf" }),
    row({ id: "/models/qwen", path: "/models/qwen" }),
  ]);
  assert.equal(dir?.isGguf, true);
  assert.equal(dir?.isDirectGguf, undefined);
  assert.equal(plain?.isGguf, undefined);
});

test("an oMLX folder with a plain name is an MLX row in the On Device picker", async () => {
  const { readFileSync } = await import("node:fs");
  const { localRowIsMlx } = await import("../src/features/hub/lib/format-filters.ts");
  const { matchesFormat, nameLooksGguf } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  const source = readFileSync(
    new URL(
      "../src/components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
      import.meta.url,
    ),
    "utf8",
  );
  const body = /function loraFormat\(lora: LoraModelOption\): FormatTone \{([\s\S]*?)\n\}/.exec(source);
  assert.ok(body, "loraFormat moved");
  const mlxSegment = /const MLX_PATH_SEGMENT = (\/[^\n]+\/[a-z]*);/.exec(source);
  assert.ok(mlxSegment, "the format regex moved");
  const loraFormat = new Function(
    "localRowIsMlx",
    "nameLooksGguf",
    "MLX_PATH_SEGMENT",
    "lora",
    body[1],
  ).bind(
    null,
    localRowIsMlx,
    nameLooksGguf,
    new Function(`return ${mlxSegment[1]}`)(),
  ) as (lora: unknown) => string;

  const omlx = row({
    id: "/Users/me/.omlx/models/Qwen3-8B-4bit",
    display_name: "Qwen3-8B-4bit",
    path: "/Users/me/.omlx/models/Qwen3-8B-4bit",
    source: "omlx",
    model_format: "safetensors",
  });
  const [option] = chatLocalModelOptions([omlx]);
  assert.equal(option?.localSource, "omlx");
  const format = loraFormat(option);
  assert.equal(format, "mlx");
  assert.equal(matchesFormat({ kind: "local", format } as never, "mlx"), true);
  assert.equal(matchesFormat({ kind: "local", format } as never, "safetensors"), false);

  const [custom] = chatLocalModelOptions([
    row({ id: "/models/Qwen3-8B-4bit", path: "/models/Qwen3-8B-4bit", source: "custom" }),
  ]);
  assert.equal(custom?.localSource, "custom");

  const formatOf = (folder: string, repo: string) =>
    loraFormat(
      chatLocalModelOptions([
        snapshot(`/${folder}/hub/models--${repo.replace("/", "--")}/snapshots/abc`, {
          model_id: repo,
        }),
      ])[0],
    );
  assert.equal(formatOf("gguf-cache", "org/Text"), "checkpoint");
  assert.equal(formatOf("mlx/old", "org/Text"), "checkpoint");
  assert.equal(formatOf("old", "mlx-community/Text-4bit"), "mlx");
  assert.equal(loraFormat(custom), "checkpoint");
});

test("a cache snapshot with GGUF and safetensors files is offered as GGUF, whichever row comes first", () => {
  const id = String.raw`E:\hub\models--org--mixed\snapshots\1`;
  const both = ["safetensors", "gguf"].map((model_format) => snapshot(id, { model_format }));
  for (const rows of [both, [both[1], both[0]]]) {
    assert.deepEqual(
      chatLocalModelOptions(rows).map((option) => [option.id, option.isGguf]),
      [[id, true]],
    );
  }
  const [weights] = chatLocalModelOptions([
    both[0],
    snapshot(id, { model_format: "gguf", partial: true }),
  ]);
  assert.equal(weights?.modelFormat, "safetensors");
});
