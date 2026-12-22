// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  messageModelStamp,
  modelSwitchRows,
} from "../src/features/chat/model-switch.ts";
import { readSrc } from "./helpers/kit.ts";

const user = (id: string) => ({ id, role: "user", metadata: { custom: {} } });
const reply = (id: string, modelStamp: Record<string, string>) => ({
  id,
  role: "assistant",
  metadata: { custom: { modelStamp } },
});
const QWEN = {
  modelId: "unsloth/Qwen3-0.6B-GGUF",
  ggufVariant: "Q4_K_M",
  label: "Qwen3 0.6B",
  providerType: "local",
};
const GEMMA = {
  modelId: "unsloth/gemma-3-1b-it-GGUF",
  label: "Gemma 3 1B",
  providerType: "local",
};
const GPT = {
  modelId: "external::openai::gpt-5",
  label: "gpt-5",
  providerType: "openai",
  providerName: "OpenAI",
};

test("a switch between local models is captioned over the prompt that switched", () => {
  const rows = modelSwitchRows([
    user("u1"),
    reply("a1", QWEN),
    user("u2"),
    reply("a2", GEMMA),
    user("u3"),
    reply("a3", GEMMA),
  ]);
  assert.deepEqual([...rows.keys()], ["u2"]);
  assert.equal(rows.get("u2")?.from.label, "Qwen3 0.6B");
  assert.equal(rows.get("u2")?.to.label, "Gemma 3 1B");
});

test("local to a connection and back are both captioned", () => {
  const rows = modelSwitchRows([
    user("u1"),
    reply("a1", QWEN),
    user("u2"),
    reply("a2", GPT),
    user("u3"),
    reply("a3", QWEN),
  ]);
  assert.deepEqual([...rows.keys()], ["u2", "u3"]);
  assert.equal(rows.get("u2")?.to.providerName, "OpenAI");
});

test("another quant of the same GGUF is a switch; an unrecorded quant is not", () => {
  const q8 = { ...QWEN, ggufVariant: "Q8_0" };
  const { ggufVariant: _, ...unknown } = QWEN;
  assert.deepEqual(
    [
      ...modelSwitchRows([
        user("u1"),
        reply("a1", QWEN),
        user("u2"),
        reply("a2", q8),
      ]).keys(),
    ],
    ["u2"],
  );
  assert.equal(
    modelSwitchRows([
      user("u1"),
      reply("a1", QWEN),
      user("u2"),
      reply("a2", unknown),
    ]).size,
    0,
  );
});

test("the first reply and replies with no recorded model draw nothing", () => {
  const unstamped = { id: "a2", role: "assistant", metadata: { custom: {} } };
  const rows = modelSwitchRows([
    user("u1"),
    reply("a1", QWEN),
    user("u2"),
    unstamped,
    user("u3"),
    reply("a3", QWEN),
  ]);
  assert.equal(rows.size, 0);
});

test("replies saved before the stamp fall back to their response details and context usage", () => {
  const details = {
    id: "a",
    role: "assistant",
    metadata: {
      custom: {
        responseDetails: {
          modelId: "m/a",
          modelLabel: "A",
          providerType: "local",
        },
      },
    },
  };
  const usage = {
    id: "b",
    role: "assistant",
    metadata: { custom: { contextUsage: { modelId: "m/b" } } },
  };
  assert.deepEqual(messageModelStamp(details), {
    modelId: "m/a",
    label: "A",
    providerType: "local",
  });
  assert.deepEqual(messageModelStamp(usage), { modelId: "m/b" });
  assert.deepEqual(
    [...modelSwitchRows([user("u1"), details, user("u2"), usage]).keys()],
    ["u2"],
  );
});

test("a reply rebuilt after a reload or Stop keeps its connection, so no switch is drawn", () => {
  const rebuilt = {
    modelId: "org/model",
    modelLabel: "org/model",
    responseModelId: "org/model",
    providerId: "abc",
    providerName: "Mine",
    providerType: "custom",
  };
  const live = { modelId: "external::abc::org%2Fmodel", label: "org/model" };
  assert.deepEqual(
    modelSwitchRows([
      { id: "u1", role: "user" },
      { id: "a1", role: "assistant", metadata: { custom: { responseDetails: rebuilt } } },
      { id: "u2", role: "user" },
      { id: "a2", role: "assistant", metadata: { custom: { modelStamp: live } } },
    ]),
    modelSwitchRows([]),
  );
});

test("each reply is stamped from its first streamed chunk, and the caption sits over user messages", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /const liveCustom = \(\) => \(\{\s*modelStamp,/);
  assert.match(
    adapter,
    /responseDetails: buildResponseDetails\(finishedAt\),\s*modelStamp,/,
  );
  assert.match(
    adapter,
    /\.\.\.\(!isExternalRequest && runtime\.activeGgufVariant \? \{ ggufVariant: runtime\.activeGgufVariant \} : \{\}\),/,
  );
  assert.match(
    readSrc("components/assistant-ui/thread.tsx"),
    /\{\.\.\.focusReveal\}\s*>\s*<ModelSwitchCaption align=\{characterParts \? "start" : "end"\} \/>/,
  );
});

test("audio replies are stamped too, so a switch to or from an audio model is captioned", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const stamp = adapter.indexOf("const modelStamp: ModelStamp = {");
  const audio = adapter.indexOf(
    "if (activeModel?.isAudio && !activeModel?.hasAudioInput) {",
  );
  assert.ok(
    stamp > 0 && audio > stamp,
    "the stamp is built before the audio branch returns",
  );
  assert.match(
    adapter.slice(audio),
    /^[\s\S]*?const audioMetadata = \{ metadata: \{ custom: \{ modelStamp, \.\.\.roleplayCustom \} \} \};/,
  );
  const tts = {
    modelId: "unsloth/orpheus-3b-0.1-ft",
    label: "Orpheus 3B",
    providerType: "local",
  };
  const rows = modelSwitchRows([
    user("u1"),
    reply("a1", QWEN),
    user("u2"),
    reply("a2", tts),
    user("u3"),
    reply("a3", QWEN),
  ]);
  assert.deepEqual([...rows.keys()], ["u2", "u3"]);
});

test("rebuilding the rows on each streamed chunk keeps every caption's object, so none re-renders", () => {
  const earlier = [
    user("u1"),
    reply("a1", QWEN),
    user("u2"),
    reply("a2", GEMMA),
    user("u3"),
  ];
  const chunk = (text: string) => [
    ...earlier,
    { ...reply("a3", { ...GPT }), content: [{ type: "text", text }] },
  ];
  const first = modelSwitchRows(chunk("Hel"));
  const second = modelSwitchRows(chunk("Hello"));
  assert.notEqual(first, second);
  assert.ok(first.get("u3"));
  assert.equal(second.get("u2"), first.get("u2"));
  assert.equal(second.get("u3"), first.get("u3"));
});
