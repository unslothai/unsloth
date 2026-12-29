// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { store: storage } = installLocalStorageFake();
storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { stepConnectedModelInLocalChat } = await import("../src/features/chat/components/chat-model-notice-switch.ts");
const { useChatRuntimeStore, withChatOwnedSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");

const LOCAL = "unsloth/Qwen3-0.6B-GGUF";
const CLOUD = "external::openai::gpt-6-luna";
const REMEMBERED = "unsloth_chat_last_external_checkpoint";
const page = readSrc("features/chat/chat-page.tsx");
const step = (checkpoint: string, onDevice: boolean, listed: boolean, left = "") =>
  stepConnectedModelInLocalChat({ checkpoint, left, onDevice, listed });

test("a chat held with a local model leaves the connected model another chat used", () => {
  assert.deepEqual(step(CLOUD, true, true), { checkpoint: "", left: "" });
  assert.deepEqual(step(CLOUD, true, false), { checkpoint: "", left: "" });
  assert.equal(step(LOCAL, true, true).checkpoint, LOCAL, "a local model may answer for another");
  assert.equal(step("", true, true).checkpoint, "");
});

test("a chat whose model is gone stays on the connected model, as a send without one could start a download", () => {
  assert.deepEqual(step(CLOUD, false, true), { checkpoint: CLOUD, left: "" });
});

test("while the models on this computer are not listed yet, the chat leaves and comes back only if its model is gone", () => {
  const waiting = step(CLOUD, false, false);
  assert.deepEqual(waiting, { checkpoint: "", left: CLOUD });
  assert.deepEqual(step(waiting.checkpoint, false, false, waiting.left), waiting, "a list that never comes changes nothing");
  assert.deepEqual(step(waiting.checkpoint, true, true, waiting.left), { checkpoint: "", left: "" });
  assert.deepEqual(step(waiting.checkpoint, false, true, waiting.left), { checkpoint: CLOUD, left: "" });
  assert.deepEqual(step(LOCAL, false, true, waiting.left), { checkpoint: LOCAL, left: "" }, "a model loaded meanwhile stays");
});

test("leaving keeps the chat's own choices and the model New chat opens on", () => {
  const store = () => useChatRuntimeStore.getState();
  store().setCheckpoint(CLOUD, null);
  useChatRuntimeStore.setState({ activeThreadId: "chat", chatOwnsModel: true });
  store().applyThreadScopedSettings("chat", { reasoningEnabled: false, toolsEnabled: true, codeToolsEnabled: false });
  const own = withChatOwnedSettings(store());
  store().clearCheckpoint({ persist: false, preserveChatRuns: true });
  assert.equal(store().reasoningEnabled, true, "clearing alone forgets the chat's Thinking");
  assert.deepEqual([own.reasoningEnabled, own.toolsEnabled, own.codeToolsEnabled], [false, true, false]);
  assert.equal(store().newChatModel.modelId, CLOUD);
  assert.equal(storage.get(REMEMBERED), CLOUD);
});

function slice(from: string, to: string): string {
  const start = page.indexOf(from);
  assert.ok(start > 0, from);
  return page.slice(start, page.indexOf(to, start));
}

test("opening a saved chat checks its model again when the lists arrive, and never after a pick", () => {
  const leave = slice("leaveConnectedModelRef.current = (own) => {", "[handleCheckpointChange, onDeviceListed");
  assert.match(leave, /store\.clearCheckpoint\(\{ persist: false, preserveChatRuns: true \}\);/);
  assert.doesNotMatch(leave, /selectModel|stageOrLoad|persistChatModelSelection\(/);
  const opened = slice("const asOpened = () => open", "const inventoryRefreshStartedRef");
  assert.match(opened, /userPickCountRef\.current === picksAtOpenRef\.current;/);
  assert.ok(
    opened.indexOf("persistChatModelSelection.whenSettled(noticeOpenKey)") < opened.indexOf("getStoredChatThread(noticeOpenKey)"),
    "a pick still being saved is this chat's model",
  );
  assert.match(opened, /if \(!thread \|\| !asOpened\(\)\) return;[\s\S]*leaveConnectedModelRef\.current\(own\);/);
  assert.match(opened, /\[noticeOpenKey, modelOperationInProgress, onDeviceListed\]/);
  assert.match(page, /if \(modelOperationInProgress\) leftConnectedModelRef\.current = "";/);
  assert.match(slice("const handleAutoSwitchToChatModel", "\n  );\n"), /if \(wanted\(\)\) leaveConnectedModelRef\.current\(target\);/);
});

test("a chat whose assistants all have a model of their own is left alone", async () => {
  const cast = {
    own: { id: "own", model: { id: CLOUD } },
    local: { id: "local", model: { id: LOCAL } },
    plain: { id: "plain", model: null },
  };
  const scene = (...ids: string[]) => ({ cast: ids });
  const scenes: Record<string, { cast: string[] } | null> = {
    alone: scene("own"),
    both: scene("own", "local"),
    mixed: scene("own", "plain"),
    plain: scene("plain"),
    ordinary: null,
  };
  const { onlyOwnModelsAnswer } = loadWithStubs<typeof import("../src/features/characters/own-models-only.ts")>(
    new URL("../src/features/characters/own-models-only.ts", import.meta.url),
    {
      "./answering-model": {
        ownAnsweringModel: (character: { model: unknown }, runtime: { params: { checkpoint: string } }) => {
          assert.equal(runtime.params.checkpoint, "", "the picked model must not hide an assistant's own");
          return character.model;
        },
      },
      "./chat-gate": { isCharacterChat: (id: string) => () => id !== "unknown" },
      "./chat-runtime": {
        loadParticipants: async ({ cast: ids }: { cast: (keyof typeof cast)[] }) => ({ cast: ids.map((id) => cast[id]) }),
      },
      "./speaker-model": { useFailedSpeakerModels: { getState: () => ({ failed: new Set() }) } },
      "./store": { useCharactersStore: { getState: () => ({ loadScene: async (id: string) => scenes[id] }) } },
    },
  );
  const answers = Object.fromEntries(
    await Promise.all([...Object.keys(scenes), "unknown"].map(async (id) => [id, await onlyOwnModelsAnswer(id, [])])),
  );
  assert.deepEqual(answers, { alone: true, both: true, mixed: false, plain: false, ordinary: false, unknown: false });
});
