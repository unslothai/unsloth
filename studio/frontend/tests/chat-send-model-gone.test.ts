// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { beforeEach } from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

installLocalStorageFake().store.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);
await import("./helpers/store-stubs/settings-http.ts");
await import("./helpers/store-stubs/chat-history-storage.ts");
const { useChatRuntimeStore: store } = await import("../src/features/chat/stores/chat-runtime-store.ts");
const { isExternalModelId } = await import("../src/features/chat/external-providers.ts");
const { servedCheckpoint } = await import("../src/features/hub/lib/model-identity.ts");
const displaced = await import("../src/features/chat/lib/displaced-chat-model.ts");
const speech = await import("../src/features/chat/lib/speech-only-status.ts");
const { pollSignal, withAbort } = await import("../src/features/hub/lib/abort-signals.ts");
const { isTranslationHeldSlot } = await import("../src/lib/translation-models.ts");

const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");
const cut = (from: string, to: string) => {
  const start = ADAPTER.indexOf(from);
  const end = ADAPTER.indexOf(to, start);
  assert.ok(start >= 0 && end > start, from);
  return ADAPTER.slice(start, end);
};
const js = ts.transpileModule(
  `${cut("async function localModelIsGone(", "const MAX_AUTO_LOAD_ATTEMPTS")}
return async (options, queuedRunSettings) => {
  const abortSignal = new AbortController().signal;
  let runtime = useChatRuntimeStore.getState();
  if (queuedRunSettings) runtime = { ...runtime, ...queuedRunSettings };
  ${cut("      let reloading: ReloadedModel", "      const threadAlreadyResearched")}
  reloads.push(reloading);
  return runtime.params.checkpoint;
};`,
  { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } },
).outputText;

const SHOWN = "unsloth/shown-GGUF";
const NPU = "lemonade:tiny";
const CLOUD = "external::provider::cloud";
const EMPTY = { active_model: null, loading: [] };
let status: Record<string, unknown> | null = EMPTY;
let idleUnload = false;
let statusHangs = false;
let settingsHang = false;
let whileAsking = () => {};
const NEVER = new Promise<never>(() => {});
let asked: string[] = [];
let reloads: unknown[] = [];
const deps = {
  ...displaced,
  ...speech,
  isExternalModelId,
  isTranslationHeldSlot,
  pollSignal,
  withAbort,
  servedCheckpoint,
  useChatRuntimeStore: store,
  readIdleUnloadArmed: async () => (settingsHang ? NEVER : idleUnload),
  reloads: { push: (reload: unknown) => reloads.push(reload) },
  isNpuModelId: (id: string) => id === NPU,
  getInferenceStatus: async (_signal: AbortSignal, model: string) => {
    asked.push(model);
    whileAsking();
    if (statusHangs) return NEVER;
    if (!status) throw new Error("server away");
    return status;
  },
};
const send = new Function(...Object.keys(deps), js)(...Object.values(deps)) as (
  options: { pairId?: string },
  queued?: { params: { checkpoint: string }; activeGgufVariant?: string | null },
) => Promise<string>;
const shown = () => store.getState().params.checkpoint;

beforeEach(() => {
  [status, idleUnload, asked, reloads] = [EMPTY, false, [], []];
  [statusHangs, settingsHang] = [false, false];
  whileAsking = () => {};
  displaced.clearChatModelDisplaced();
  store.getState().setCheckpoint(SHOWN, "Q4_K_M");
  store.setState({ modelLoading: false, reasoningEnabled: true, loadedIsGguf: true, activeNativePathToken: null, loras: [] });
});

test("a model unloaded elsewhere is loaded again by the next message", async () => {
  assert.equal(await send({}), "", "an empty name takes the path that loads the last used model");
  assert.equal(shown(), "");
  assert.deepEqual(reloads, [{ id: SHOWN, kind: "gguf", ggufVariant: "Q4_K_M", reasoningEnabled: true }]);
});

test("also when a voice model took its place", async () => {
  status = { active_model: "unsloth/orpheus-3b", is_audio: true, audio_type: "snac", loading: [] };
  assert.equal(await send({}), "");
});

test("a queued message drops the name it was queued with", async () => {
  const queued = { params: { ...store.getState().params } };
  assert.equal(await send({}, queued), "");
  assert.equal(queued.params.checkpoint, "");
});

for (const [picked, quant] of [["unsloth/picked-GGUF", "Q4_K_M"], [SHOWN, "Q8_0"]]) {
  test(`${picked} ${quant} picked while the server is asked does not answer a message queued for another`, async () => {
    whileAsking = () => store.getState().setCheckpoint(picked, quant);
    const { params, activeGgufVariant } = store.getState();
    const queued = { params: { ...params }, activeGgufVariant };
    assert.equal(await send({}, queued), SHOWN);
    assert.equal(queued.params.checkpoint, SHOWN);
    assert.equal(shown(), picked);
    assert.deepEqual(reloads, [null]);
  });
}

test("two messages sent at once share one reload", async () => {
  assert.deepEqual(await Promise.all([send({}), send({})]), ["", ""]);
  assert.equal(reloads[0], reloads[1]);
  assert.ok(reloads[0]);
});

test("a model for the NPU, which the reload cannot find, stays", async () => {
  store.getState().setCheckpoint(NPU);
  assert.equal(await send({}), NPU);
  assert.deepEqual(asked, []);
});

const KEEPS: Record<string, () => void> = {
  "a chat model is loaded": () => {
    status = { active_model: SHOWN, loading: [] };
  },
  "another chat model is loaded": () => {
    status = { active_model: "unsloth/other", loading: [] };
  },
  "a load is running on the server": () => {
    status = { active_model: null, loading: [SHOWN] };
  },
  "it is a LoRA, which the reload cannot find": () => store.setState({ loras: [{ id: SHOWN }] as never }),
  "it was opened from a file on this computer": () => store.setState({ activeNativePathToken: "token" }),
  "another account's model is loaded": () => {
    status = { loaded: [], loading: [], yours: false };
  },
  "the server cannot be read": () => {
    status = null;
  },
  "the server unloaded it for being idle": () => {
    idleUnload = true;
  },
  "a character's model holds its place": () =>
    displaced.markChatModelDisplaced({ checkpoint: SHOWN, variant: "Q4_K_M" } as never),
};
for (const [name, change] of Object.entries(KEEPS)) {
  test(`the shown model stays when ${name}`, async () => {
    change();
    assert.equal(await send({}), SHOWN);
    assert.equal(shown(), SHOWN);
  });
}

for (const what of ["status", "idle setting"]) {
  test(`a server that never answers with its ${what} holds the message for about a second`, async () => {
    if (what === "status") statusHangs = true;
    else settingsHang = true;
    const keepAlive = setTimeout(() => {}, 10_000);
    const start = performance.now();
    assert.equal(await send({}), SHOWN);
    clearTimeout(keepAlive);
    assert.ok(performance.now() - start < 5_000);
  });
}

test("the server is not asked for a connected model, a compare pane or during a load", async () => {
  await send({ pairId: "pair" });
  store.setState({ modelLoading: true });
  await send({});
  store.setState({ modelLoading: false });
  store.getState().setCheckpoint(CLOUD);
  assert.equal(await send({}), CLOUD);
  assert.deepEqual(asked, []);
});

test("the reloaded model keeps this chat's Thinking choice, another model takes its own", async () => {
  const { resolveReasoningEnabledOnLoad } = await import(
    "../src/features/model-picker/components/model-selector/reasoning-enabled-pin.ts"
  );
  const scope = {
    resolveReasoningEnabledOnLoad,
    pinnedReasoningEnabled: () => null,
    reasoningCapsFromLoad: () => ({ supportsReasoningOff: true }),
    reasoningDefaultOnLoad: () => true,
  };
  const enabled = new Function(
    ...Object.keys(scope),
    ts.transpileModule(
      `${cut("function autoLoadReasoningEnabled(", "function autoLoadReasoningEffort(")}
${cut("function normalizeTarget(", "\n}\n")}
}
return autoLoadReasoningEnabled;`,
      { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } },
    ).outputText,
  )(...Object.values(scope)) as (...args: unknown[]) => boolean;
  const reloading = { id: SHOWN, reasoningEnabled: false };
  const load = { supports_reasoning: true };
  assert.equal(enabled(load, SHOWN, "/models/shown", SHOWN, reloading), false);
  assert.equal(enabled(load, "unsloth/other", "unsloth/other", "unsloth/other", reloading), true);
  assert.equal(enabled(load, SHOWN), true);
});
