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
      // biome-ignore lint/style/useNamingConvention: API schema
      row({ source: "hf_cache", active_cache: true }),
      // biome-ignore lint/style/useNamingConvention: API schema
      row({ source: "hf_cache", active_cache: null }),
    ]),
    [],
  );
});

test("inactive custom-folder hf_cache snapshots are admitted under Custom Folders with format metadata", () => {
  const winSnap =
    String.raw`E:\D\unsloth studio desktop models\hub\models--unsloth--gemma-4-26B-A4B-it-qat-GGUF\snapshots\abc123`;
  const winSnapDup =
    "e:/D/unsloth studio desktop models/hub/models--unsloth--gemma-4-26B-A4B-it-qat-GGUF/snapshots/abc123/";
  const stSnap =
    String.raw`E:\old unsloth and models\cache\huggingface\hub\models--XHToken--Spark-X2.6-4B\snapshots\def456`;

  const options = chatLocalModelOptions([
    row({
      id: winSnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      load_id: winSnap,
      path: winSnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      display_name: "gemma-4-26B-A4B-it-qat-GGUF",
      source: "hf_cache",
      // biome-ignore lint/style/useNamingConvention: API schema
      active_cache: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      model_id: "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: "gguf",
      // biome-ignore lint/style/useNamingConvention: API schema
      format_variant: null,
      // biome-ignore lint/style/useNamingConvention: API schema
      capabilities: { can_chat: true },
    }),
    row({
      id: winSnapDup,
      // biome-ignore lint/style/useNamingConvention: API schema
      load_id: winSnapDup,
      path: winSnapDup,
      // biome-ignore lint/style/useNamingConvention: API schema
      display_name: "gemma-4-26B-A4B-it-qat-GGUF",
      source: "hf_cache",
      // biome-ignore lint/style/useNamingConvention: API schema
      active_cache: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      model_id: "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: "gguf",
    }),
    row({
      id: stSnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      load_id: stSnap,
      path: stSnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      display_name: "Spark-X2.6-4B",
      source: "hf_cache",
      // biome-ignore lint/style/useNamingConvention: API schema
      active_cache: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      model_id: "XHToken/Spark-X2.6-4B",
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: "safetensors",
      // biome-ignore lint/style/useNamingConvention: API schema
      format_variant: "bf16",
      // biome-ignore lint/style/useNamingConvention: API schema
      capabilities: { can_chat: true },
    }),
  ]);

  assert.equal(options.length, 2);
  const [gguf, st] = options;
  assert.equal(gguf?.id, winSnap);
  assert.equal(gguf?.baseModel, "Custom Folders");
  assert.equal(gguf?.localSource, "hf_cache");
  assert.equal(gguf?.isGguf, true);
  assert.equal(gguf?.isDirectGguf, undefined);
  assert.equal(localGgufKindFor(gguf, true), "variants");
  assert.equal(gguf?.modelId, "unsloth/gemma-4-26B-A4B-it-qat-GGUF");
  assert.equal(gguf?.modelFormat, "gguf");
  assert.equal(gguf?.formatVariant, undefined);
  assert.equal(gguf?.requiresVariant, undefined);

  assert.equal(st?.id, stSnap);
  assert.equal(st?.baseModel, "Custom Folders");
  assert.equal(st?.localSource, "hf_cache");
  assert.equal(st?.isGguf, undefined);
  assert.equal(st?.modelId, "XHToken/Spark-X2.6-4B");
  assert.equal(st?.modelFormat, "safetensors");
  assert.equal(st?.formatVariant, "bf16");
  assert.equal(st?.requiresVariant, undefined);

  const precisionSnap =
    String.raw`E:\custom\hub\models--org--Mixed-Repo\snapshots\rev1\4bit`;
  const ordinarySnap =
    String.raw`E:\custom\hub\models--org--Ordinary-Repo\snapshots\rev1`;
  const variantOptions = chatLocalModelOptions([
    row({
      id: precisionSnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      load_id: precisionSnap,
      path: precisionSnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      display_name: "Mixed-Repo",
      source: "hf_cache",
      // biome-ignore lint/style/useNamingConvention: API schema
      active_cache: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      model_id: "org/Mixed-Repo",
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: "safetensors",
      // biome-ignore lint/style/useNamingConvention: API schema
      format_variant: null,
      // biome-ignore lint/style/useNamingConvention: API schema
      capabilities: { can_chat: true, requires_variant: true },
    }),
    row({
      id: ordinarySnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      load_id: ordinarySnap,
      path: ordinarySnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      display_name: "Ordinary-Repo",
      source: "hf_cache",
      // biome-ignore lint/style/useNamingConvention: API schema
      active_cache: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      model_id: "org/Ordinary-Repo",
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: "safetensors",
      // biome-ignore lint/style/useNamingConvention: API schema
      format_variant: null,
      // biome-ignore lint/style/useNamingConvention: API schema
      capabilities: { can_chat: true, requires_variant: false },
    }),
  ]);
  assert.equal(variantOptions.length, 2);
  assert.equal(variantOptions[0]?.requiresVariant, true);
  assert.equal(variantOptions[1]?.requiresVariant, undefined);

  // POSIX paths differing only by case stay distinct (Linux filesystems are case-sensitive).
  const posixOptions = chatLocalModelOptions([
    row({
      id: "/mnt/Models/Qwen",
      // biome-ignore lint/style/useNamingConvention: API schema
      load_id: "/mnt/Models/Qwen",
      path: "/mnt/Models/Qwen",
      source: "custom",
    }),
    row({
      id: "/mnt/models/Qwen",
      // biome-ignore lint/style/useNamingConvention: API schema
      load_id: "/mnt/models/Qwen",
      path: "/mnt/models/Qwen",
      source: "custom",
    }),
  ]);
  assert.deepEqual(
    posixOptions.map((o) => o.id),
    ["/mnt/Models/Qwen", "/mnt/models/Qwen"],
  );
});

test("inactive hf_cache snapshots exclude non-chat, companion-prefetch, partial, and non-chat-task rows", () => {
  const base = (over: Record<string, unknown>) =>
    row({
      id: String.raw`E:\hub\models--org--demo\snapshots\111`,
      // biome-ignore lint/style/useNamingConvention: API schema
      load_id: String.raw`E:\hub\models--org--demo\snapshots\111`,
      path: String.raw`E:\hub\models--org--demo\snapshots\111`,
      source: "hf_cache",
      // biome-ignore lint/style/useNamingConvention: API schema
      active_cache: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: "gguf",
      ...over,
    });

  const options = chatLocalModelOptions([
    // biome-ignore lint/style/useNamingConvention: API schema
    base({ id: String.raw`E:\hub\models--org--emb\snapshots\1`, load_id: String.raw`E:\hub\models--org--emb\snapshots\1`, capabilities: { can_chat: false } }),
    // biome-ignore lint/style/useNamingConvention: API schema
    base({ id: String.raw`E:\hub\models--org--pref\snapshots\2`, load_id: String.raw`E:\hub\models--org--pref\snapshots\2`, companion_prefetch: true }),
    // biome-ignore lint/style/useNamingConvention: API schema
    base({ id: String.raw`E:\hub\models--org--part\snapshots\3`, load_id: String.raw`E:\hub\models--org--part\snapshots\3`, partial: true }),
    // biome-ignore lint/style/useNamingConvention: API schema
    base({ id: String.raw`E:\hub\models--org--img\snapshots\4`, load_id: String.raw`E:\hub\models--org--img\snapshots\4`, task: "text-to-image" }),
    // biome-ignore lint/style/useNamingConvention: API schema
    base({ id: String.raw`E:\hub\models--org--feat\snapshots\5`, load_id: String.raw`E:\hub\models--org--feat\snapshots\5`, task: "feature-extraction" }),
    // biome-ignore lint/style/useNamingConvention: API schema
    base({ id: String.raw`E:\hub\models--org--asr\snapshots\6`, load_id: String.raw`E:\hub\models--org--asr\snapshots\6`, task: "automatic-speech-recognition" }),
    // Non-path load_id is not a pinned local snapshot
    // biome-ignore lint/style/useNamingConvention: API schema
    base({ id: "org/not-a-path", load_id: "org/not-a-path", path: "org/not-a-path" }),
  ]);

  assert.deepEqual(options, []);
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

test("a cache snapshot that cannot chat is left out unless it is audio; other sources are listed as before", () => {
  const customHfTtsSnap =
    String.raw`E:\old\hub\models--unsloth--orpheus-3b-0.1-ft\snapshots\abc123`;
  const customHfEmbSnap =
    String.raw`E:\old\hub\models--BAAI--bge-large-en\snapshots\def456`;

  const options = chatLocalModelOptions([
    row({
      id: "/models/orpheus-local",
      path: "/models/orpheus-local",
      // biome-ignore lint/style/useNamingConvention: API schema
      display_name: "orpheus-local",
      source: "custom",
      task: "text-to-speech",
      // biome-ignore lint/style/useNamingConvention: API schema
      audio_type: "snac",
      // biome-ignore lint/style/useNamingConvention: API schema
      capabilities: { can_chat: false },
    }),
    row({
      id: customHfTtsSnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      load_id: customHfTtsSnap,
      path: customHfTtsSnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      display_name: "orpheus-3b-0.1-ft",
      source: "hf_cache",
      // biome-ignore lint/style/useNamingConvention: API schema
      active_cache: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      model_id: "unsloth/orpheus-3b-0.1-ft",
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: "safetensors",
      task: "text-to-speech",
      // biome-ignore lint/style/useNamingConvention: API schema
      audio_type: "snac",
      // biome-ignore lint/style/useNamingConvention: API schema
      capabilities: { can_chat: false },
    }),
    row({
      id: "/models/bge-local",
      path: "/models/bge-local",
      source: "models_dir",
      // biome-ignore lint/style/useNamingConvention: API schema
      capabilities: { can_chat: false },
    }),
    row({
      id: customHfEmbSnap,
      // biome-ignore lint/style/useNamingConvention: API schema
      load_id: customHfEmbSnap,
      path: customHfEmbSnap,
      source: "hf_cache",
      // biome-ignore lint/style/useNamingConvention: API schema
      active_cache: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: "safetensors",
      task: "text-generation",
      // biome-ignore lint/style/useNamingConvention: API schema
      capabilities: { can_chat: false },
    }),
  ]);

  assert.deepEqual(
    options.map((option) => [option.id, option.audioType]),
    [
      ["/models/orpheus-local", "snac"],
      [customHfTtsSnap, "snac"],
      ["/models/bge-local", undefined],
    ],
  );
  for (const option of options.filter((option) => option.audioType)) {
    const pipelineTag = audioPipelineTagFor(option.audioType, true, false);
    assert.equal(pipelineTag, "text-to-speech");
    assert.equal(
      audioPickIsRoutable({
        id: option.id,
        task: pipelineTag,
        isGguf: Boolean(option.isGguf),
        isCurated: false,
        isLocalCheckpoint: true,
        audioType: option.audioType,
      }),
      true,
    );
  }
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

  const snapshot = (folder: string, repo: string) => {
    const id = `/${folder}/hub/models--${repo.replace("/", "--")}/snapshots/abc`;
    const [cached] = chatLocalModelOptions([
      row({
        id,
        path: id,
        source: "hf_cache",
        active_cache: false,
        model_id: repo,
        model_format: "safetensors",
      }),
    ]);
    return loraFormat(cached);
  };
  assert.equal(snapshot("gguf-cache", "org/Text"), "checkpoint");
  assert.equal(snapshot("mlx/old", "org/Text"), "checkpoint");
  assert.equal(snapshot("old", "mlx-community/Text-4bit"), "mlx");
  assert.equal(loraFormat(custom), "checkpoint");
});

test("a cache snapshot with GGUF and safetensors files is offered as GGUF, whichever row comes first", () => {
  const id = String.raw`E:\hub\models--org--mixed\snapshots\1`;
  const snapshot = (format: string) =>
    row({
      id,
      path: id,
      source: "hf_cache",
      // biome-ignore lint/style/useNamingConvention: API schema
      active_cache: false,
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: format,
    });
  for (const formats of [
    ["safetensors", "gguf"],
    ["gguf", "safetensors"],
  ]) {
    const options = chatLocalModelOptions(formats.map(snapshot));
    assert.deepEqual(
      options.map((option) => [option.id, option.isGguf]),
      [[id, true]],
    );
  }
});
