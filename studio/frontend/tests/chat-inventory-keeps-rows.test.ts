// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Each model picker open refreshes both lists. A new array for the same answer rebuilds every picker
// row and reads the quants of every local GGUF folder again.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

installLocalStorageFake();
register("./thread-sampling-resolver.mjs", import.meta.url);

const { useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const state = () => useChatRuntimeStore.getState();

const lora = (id: string, sizeBytes = 1) => ({
  id,
  name: id,
  baseModel: "unsloth/base",
  updatedAt: 1,
  exportType: "gguf" as const,
  sizeBytes,
});
const model = (id: string, isVision = false) => ({
  id,
  name: id,
  isVision,
  isLora: false,
  isGguf: true,
  isMlx: false,
  isAudio: false,
  hasAudioInput: false,
});

test("an unchanged refresh keeps the fine-tune and model lists", () => {
  state().setLoras([lora("a"), lora("b")]);
  state().setModels([model("x"), model("y")]);
  const { loras, models } = state();

  state().setLoras([lora("a"), lora("b")]);
  state().setModels([model("x"), model("y")]);
  assert.equal(state().loras, loras);
  assert.equal(state().models, models);
});

test("a changed refresh is shown, and keeps the rows that did not change", () => {
  state().setLoras([lora("a"), lora("b")]);
  const before = state().loras;
  // Another quant in the folder changes its size, so its quants are read again.
  state().setLoras([lora("a"), lora("b", 2)]);
  assert.notEqual(state().loras, before);
  assert.equal(state().loras[0], before[0]);
  assert.equal(state().loras[1].sizeBytes, 2);

  state().setLoras([lora("b", 2)]);
  assert.deepEqual(state().loras, [lora("b", 2)]);

  state().setModels([model("x")]);
  state().setModels([model("x", true)]);
  assert.equal(state().models[0].isVision, true);
});

test("an empty answer still settles the fine-tune list", () => {
  useChatRuntimeStore.setState({ loras: [], loraInventorySettled: false });
  state().setLoras([]);
  assert.equal(state().loraInventorySettled, true);
});
