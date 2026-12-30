// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import * as typedSites from "../src/features/chat/utils/typed-sites.ts";
import assert from "node:assert/strict";
import { register } from "node:module";
import test, { beforeEach } from "node:test";

import { composerCallbackJs, createCallback } from "./helpers/composer-callbacks.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);
await import("./helpers/store-stubs/settings-http.ts");
await import("./helpers/store-stubs/chat-history-storage.ts");

type State = Record<string, unknown> & {
  params: { checkpoint: string };
  setCheckpoint: (id: string) => void;
};
const storeModule = (await import("../src/features/chat/stores/chat-runtime-store.ts")) as unknown as Record<
  string,
  unknown
> & {
  useChatRuntimeStore: {
    getState: () => State;
    setState: (patch: Record<string, unknown>) => void;
    subscribe: (listener: (state: State) => void) => () => void;
  };
};
const { useChatRuntimeStore: store } = storeModule;
const picks = await import("../src/features/chat/utils/local-pick.ts").catch(() => ({}));
const { persistChatModelSelection, unsentChatId } = await import(
  "../src/features/chat/utils/chat-model-selection-persistence.ts"
);
const { wantsDownloadManagerStaging } = await import("../src/features/chat/utils/model-download-staging.ts");
const { withRunThreadScopedSettings } = await import("../src/features/chat/utils/thread-scoped-settings.ts");
const { modelDisplayName } = await import("../src/features/hub/lib/model-identity.ts");
const { isExternalModelId, parseExternalModelId } = await import("../src/features/chat/external-providers.ts");

const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");
const cut = (from: string, to: string) => {
  const start = ADAPTER.indexOf(from);
  const end = ADAPTER.indexOf(to, start);
  assert.ok(start >= 0 && end > start, from);
  return ADAPTER.slice(start, end);
};
const js = ts.transpileModule(
  `${cut("async function resolveSandboxSessionId(", "const MAX_AUTO_LOAD_ATTEMPTS = 3;")}
return async function send(send = {}) {
  const { options = {}, queuedRunSettings = null, resolvedThreadId = "chat-a", chat = { modelId: "unsloth/old-GGUF", createdAt: 1 } } = send;
  const abortSignal = new AbortController().signal, rawMessages = send.messages ?? [], runConfig = {};
  const readThreadRecord = async () => chat;
  const { pickAtSend = useChatRuntimeStore.getState().localPick, creationClaim, startsChat = false } = send;
  const { shownThreadId = useChatRuntimeStore.getState().activeThreadId } = send;
  const { activeThreadEpoch = useChatRuntimeStore.getState().activeThreadEpoch } = send;
  let runtime = useChatRuntimeStore.getState();
  let queuedEmptyModelRuntime = null, speakerChatModel;
  const reloading = null;
  const runModelIntentAtStart = persistChatModelSelection.intent();
  const clearSelectedImageEditReference = () => {}, queuedEmptyModelSampling = () => ({});
${cut("          store.clearPendingImageEditReference();\n        }\n      };\n", "      if (\n        options.pairId &&\n        (options.modelType").replace(/^.*\n.*\n.*\n/, "")}
  if (send.thinking) return [params.checkpoint, runtime.reasoningEnabled, params.temperature, params.topP];
  return send.sampling ? [params.checkpoint, params.temperature, params.topP] : params.checkpoint;
};`,
  { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } },
).outputText;

const deps: Record<string, unknown> = {
  ...storeModule,
  ...picks,
  withRunThreadScopedSettings,
  modelDisplayName,
  isExternalModelId,
  persistChatModelSelection,
  unsentChatId,
  toast: { info() {}, error() {} },
  resolveQueuedEmptyLocalModel: async (signal: AbortSignal, connectedPicked: () => boolean) => {
    if (search) return search(signal, connectedPicked);
    if (serverLoads) {
      await serverLoads;
      return { loaded: true, modelRuntime: null };
    }
    store.getState().setCheckpoint(OLD);
    return { loaded: true, modelRuntime: { checkpoint: OLD } };
  },
  withChatFullAccess: (runtime: unknown) => runtime,
  withComparePaneReasoning: (runtime: unknown) => runtime,
  withComparePaneQwenSampling: (runtime: unknown) => runtime,
  withCompareSettings: (runtime: unknown) => runtime,
  mergeQueuedModelCapabilities: () => [],
  resolveCharacterTurn: async (input: { threadId: string }) => character(input.threadId),
  speakerModelRun: async ({ answers }: { answers: string | null }, runtime: State) => {
    if (!answers || answers === runtime.params.checkpoint) return { runtime, matchedAssignment: Boolean(answers) };
    return {
      runtime: { ...runtime, params: { ...runtime.params, checkpoint: answers } },
      chatModel: { checkpoint: runtime.params.checkpoint, variant: null },
    };
  },
  restoreDisplacedChatModel: async () => {},
};
let serverLoads: Promise<void> | null = null;
let search: ((signal: AbortSignal, connectedPicked: () => boolean) => Promise<unknown>) | null = null;
let character: (threadId: string) => unknown = () => null;
const send = new Function(...Object.keys(deps), js)(...Object.values(deps)) as (
  options?: Record<string, unknown>,
) => Promise<string>;

const CLOUD = "external::provider::cloud";
const { trackLocalPick, endLocalPick } = picks as typeof import("../src/features/chat/utils/local-pick.ts");
const OLD = "unsloth/old-GGUF";
const NEW = "unsloth/new-GGUF";
const checkpoint = () => store.getState().params.checkpoint;
let intent = 0;
const pick = (state: string, extra: object = {}) => ({
  localPick: { id: NEW, ggufVariant: null, threadId: "chat-a", at: 100, intent, state, ...extra },
});
const pickedByHand = (threadId: string, modelId: string) =>
  void persistChatModelSelection(threadId, modelId, null);
const later = (change: () => void) => setTimeout(change, 30);
const failed = (extra: object = {}) => {
  store.setState({ ...pick("failed", extra), modelLoading: false, loadingModelPick: null });
};

beforeEach(() => {
  for (const id of ["chat-a", "chat-b"]) pickedByHand(id, OLD);
  intent = persistChatModelSelection.intent();
  character = () => null;
  store.getState().setCheckpoint(CLOUD);
  store.setState({
    ...pick("loading"),
    activeThreadId: "chat-a",
    modelLoading: true,
    threadScopedSettingsPending: false,
  });
});

test("a message that waited for a failed load is not sent to the connected model selected before", async () => {
  later(failed);
  await assert.rejects(send(), /^Error: Not sent: new-GGUF did not load\. Pick a model, then press Retry\.$/);
  assert.equal(checkpoint(), "", "Retry must not find the connected model either");
});

test("nor when the load was cancelled or declined", async () => {
  later(() => store.setState({ ...pick("failed"), modelLoading: false }));
  await assert.rejects(send(), /Not sent: new-GGUF did not load/);
  assert.equal(checkpoint(), "");
});

test("another local model picked before does not answer for the failed one", async () => {
  store.getState().setCheckpoint(OLD);
  later(failed);
  await assert.rejects(send(), /Not sent/);
  assert.equal(checkpoint(), OLD);
});

test("a message sent while the pick is still being checked waits for its load", async () => {
  store.setState({ modelLoading: false });
  later(() => {
    store.getState().setCheckpoint(NEW);
    store.setState(pick("loaded"));
  });
  assert.equal(await send(), NEW);
});

test("a load that works answers, also when the page has gone back to a connected model for another chat", async () => {
  for (const goesTo of [null, CLOUD]) {
    store.getState().setCheckpoint(CLOUD);
    store.setState({ ...pick("loading"), activeThreadId: "chat-a", modelLoading: true });
    const sent = send();
    await trackLocalPick({ id: NEW }, async () => {
      await new Promise<void>(later);
      store.getState().setCheckpoint(NEW);
      store.setState({ modelLoading: false });
      if (!goesTo) return;
      store.setState({ activeThreadId: null });
      store.getState().setCheckpoint(OLD);
      store.getState().setCheckpoint(goesTo);
    });
    assert.equal(await sent, NEW);
  }
  assert.equal(checkpoint(), CLOUD, "the chat on screen keeps its model");
});

test("a connected chat's overrides do not replace the waiting model's defaults", async () => {
  const apply = store.getState().applyThreadScopedSettings as (id: string | null, settings: object | null) => void;
  const setParams = store.getState().setParams as (params: object, options: object) => void;
  store.setState({ settingsHydrated: true });
  apply("chat-a", { topP: 0.7 });
  try {
    let finishRead!: (row: object) => void;
    const chat = new Promise<object>((resolve) => { finishRead = resolve; });
    const sent = send({ sampling: true, chat });
    await trackLocalPick({ id: NEW }, async () => {
      await new Promise<void>(later);
      store.setState({ activeThreadId: "chat-b" });
      apply("chat-b", { temperature: 1.1 });
      finishRead({ modelId: OLD, createdAt: 1 });
      setParams({ ...store.getState().params, checkpoint: NEW, temperature: 0.31, topP: 0.41 }, { fromModelDefaults: true });
      store.setState({ modelLoading: false });
      store.getState().setCheckpoint(CLOUD);
    });
    assert.deepEqual(await sent, [NEW, 0.31, 0.7]);
    assert.equal(checkpoint(), CLOUD);
  } finally {
    apply(null, null);
  }
});

test("a message sent with no model selected stays on the model that was loaded for it", async () => {
  store.getState().setCheckpoint("");
  store.setState({ localPick: null, modelLoading: false });
  const autoLoad = send();
  store.getState().setCheckpoint(CLOUD);
  assert.equal(await autoLoad, OLD);
});

test("a background auto-load restores the model defaults under another chat's edits", async () => {
  const policy = await import("../src/features/chat/presets/preset-policy.ts");
  const scope = { ...storeModule, ...policy };
  const capture = new Function(...Object.keys(scope), ts.transpileModule(
    `${cut("function queuedResolvedModelFromStore(", "type AutoLoadOptions")}return queuedResolvedModelFromStore;`,
    { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } },
  ).outputText)(...Object.values(scope));
  const apply = store.getState().applyThreadScopedSettings as (id: string | null, settings: object | null) => void;
  const setParams = store.getState().setParams as (params: object, options: object) => void;
  store.getState().setCheckpoint("");
  store.setState({ settingsHydrated: true, localPick: null, modelLoading: false, reasoningEnabled: true });
  apply("chat-a", { topP: 0.7 });
  search = async () => {
    store.setState({ activeThreadId: "chat-b" });
    apply("chat-b", { temperature: 1.1 });
    setParams({ ...store.getState().params, checkpoint: NEW, temperature: 0.31, topP: 0.41 }, { fromModelDefaults: true });
    store.setState({ supportsReasoning: true, reasoningEnabled: false, reasoningAlwaysOn: false });
    const modelRuntime = capture(store.getState());
    store.getState().setCheckpoint(CLOUD);
    return { loaded: true, modelRuntime };
  };
  try {
    assert.deepEqual(await send({ thinking: true }), [NEW, false, 0.31, 0.7]);
  } finally {
    search = null;
    apply(null, null);
  }
});

test("a connected model picked by hand while Studio looks for a running one gets the message", async () => {
  for (const threadId of ["chat-a", "chat-b"]) {
    store.getState().setCheckpoint("");
    store.setState({ localPick: null, modelLoading: false });
    serverLoads = new Promise((resolve) => {
      later(() => {
        pickedByHand(threadId, CLOUD);
        store.getState().setCheckpoint(CLOUD);
        resolve();
      });
    });
    const sent = send().finally(() => { serverLoads = null; });
    if (threadId === "chat-a") {
      assert.equal(await sent, CLOUD);
      assert.equal(checkpoint(), CLOUD, "and the pick stays");
    } else assert.notEqual(await sent.catch(() => "not sent"), CLOUD, "one picked in another chat does not");
  }
});

test("a chat of a connected model opened while Studio looks for a running one does not end that search", async () => {
  const start = ADAPTER.indexOf("async function resolveQueuedEmptyLocalModel(");
  const real = ts.transpileModule(
    `${ADAPTER.slice(start, ADAPTER.indexOf("\n}\n", start) + 3)}return resolveQueuedEmptyLocalModel;`,
    { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } },
  ).outputText;
  let loads = 0;
  let connectedSelected = () => {};
  const scope = {
    useChatRuntimeStore: store,
    isExternalModelId,
    // What it does today when any model gets selected before the server has answered.
    autoLoadSmallestModel: async (options: { skipAdoptServerModel?: boolean }) => {
      if (options.skipAdoptServerModel) loads += 1;
      else connectedSelected();
      return { loaded: true, blockedByTrustRemoteCode: false };
    },
    waitForSettledServerStatus: async () => ({ outcome: "settled", status: { active_model: NEW, gguf_variant: "Q4_K_M" } }),
    resolveInferenceCheckpointId: (status: { active_model: string }) => status.active_model,
    isSpeechOnlyStatus: () => false,
    isTranslationHeldSlot: () => false,
    isMultimodalResponse: () => false,
    reasoningCapsFromLoad: () => ({}),
    autoLoadReasoningEnabled: () => false,
    loadedContextFields: () => ({}),
    resolvePreserveThinkingOnLoad: () => false,
    queuedResolvedModelFromStore: (state: State) => ({ checkpoint: state.params.checkpoint }),
  };
  search = new Function(...Object.keys(scope), real)(...Object.values(scope));
  try {
    for (const byHand of [false, true]) {
      store.getState().setCheckpoint(OLD);
      store.setState({ localPick: null, modelLoading: false });
      store.getState().setCheckpoint("");
      connectedSelected = () => {
        if (byHand) pickedByHand("chat-a", CLOUD);
        store.getState().setCheckpoint(CLOUD);
      };
      assert.equal(await send(), byHand ? CLOUD : NEW, "the running model, not the one used before");
      assert.equal(checkpoint(), CLOUD, "the chat on screen keeps its model");
    }
    assert.equal(loads, 0);
  } finally {
    search = null;
  }
});

test("a connected model picked in an unsent New chat gets the side question beside it, one picked in a later New chat not", async () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const from = page.indexOf("(value: string, meta: ModelSelectorChangeMeta) => {\n      const store");
  const scope = {
    useChatRuntimeStore: store,
    view: { mode: "single", newThreadNonce: "nonce" },
    newChatShownId: null,
    newChatThreadId: null,
    activeThreadId: null,
    persistChatModelSelection,
    handleCheckpointChange: () => failed({ threadId: null }),
  };
  const pickInNewChat = new Function(
    ...Object.keys(scope),
    ts.transpileModule(`return ${page.slice(from, page.indexOf(",\n    [\n", from))};`, {
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
    }).outputText,
  )(...Object.values(scope)) as (value: string, meta: object) => void;
  const setActiveThreadId = store.getState().setActiveThreadId as (id: null) => void;
  for (const laterChat of [false, true]) {
    setActiveThreadId(null);
    store.getState().setCheckpoint(CLOUD);
    store.setState({ ...pick("loading", { threadId: null, intent: persistChatModelSelection.intent() }), modelLoading: true });
    later(() => {
      if (laterChat) setActiveThreadId(null);
      pickInNewChat(CLOUD, { source: "external" });
    });
    const sent = send({ options: { side: {} }, resolvedThreadId: "side", chat: null });
    if (laterChat) await assert.rejects(sent, /Not sent/);
    else assert.equal(await sent, CLOUD);
    assert.equal(checkpoint(), CLOUD, "a previous side run must not clear the new draft's picker");
  }
});

test("a connected model picked by hand in this chat meanwhile gets the message, in another chat not", async () => {
  for (const modelLoading of [true, false]) {
    store.setState({ ...pick("loading"), modelLoading });
    later(() => {
      pickedByHand("chat-b", CLOUD);
      store.setState({ ...pick("failed"), modelLoading: false });
    });
    await assert.rejects(send(), /Not sent/);
    store.getState().setCheckpoint(CLOUD);
    store.setState({ ...pick("loading"), modelLoading });
    later(() => {
      pickedByHand("chat-a", CLOUD);
      store.setState({ ...pick("failed"), modelLoading: false });
    });
    assert.equal(await send(), CLOUD);
    pickedByHand("chat-a", NEW);
    intent = persistChatModelSelection.intent();
  }
});

test("a load that finishes during attachment preparation is still available after a chat switch", async () => {
  let pickAtSend;
  await trackLocalPick({ id: NEW }, async () => {
    pickAtSend = store.getState().localPick;
    store.getState().setCheckpoint(NEW);
    store.setState({ modelLoading: false, activeThreadId: "chat-b" });
    store.getState().setCheckpoint(CLOUD);
  });
  assert.equal(await send({ pickAtSend, shownThreadId: "chat-a" }), NEW);
  assert.equal(checkpoint(), CLOUD);
});

test("a first send admitted after a draft switch leaves the new draft's picker alone", async () => {
  const reservations = await import("../src/features/chat/utils/pre-stream-run-reservation.ts");
  const setActive = store.getState().setActiveThreadId as (id: null) => void;
  setActive(null);
  store.setState(pick("loading", { threadId: null }));
  const reserve = createCallback(composerCallbackJs("sendReservedComposer"), {
    aui: { threads: () => ({}), composer: () => ({ getState: () => ({ text: "" }), send() {} }) },
    ...reservations, preStreamThreadIds: ["draft-a"], parseExternalModelId, useChatRuntimeStore: store,
    preStreamRunReservationRef: {}, cancelAudioUpload() {}, captureUnsent() {}, claimThreadCreation() {},
    projectScope: null, formRef: {}, submittedChoice: {}, armJustSent() {},
    ...typedSites, siteChoice: { current: { key: "chat", text: "", sites: [] } }, threadListItemId: "chat",
  });
  reserve();
  const token = reservations.findPreStreamRunReservation(["draft-a"]);
  assert.ok(token);
  try {
    reservations.adoptPreStreamRunReservation(token, ["draft-a", "chat-a"]);
    setActive(null);
    failed({ threadId: null });
    const scope = { ...reservations, persistChatModelSelection, useChatRuntimeStore: store, unstable_threadId: "chat-a" };
    const read = ts.transpileModule(
      `${cut("const runModelIntentAtStart =", "const authEpoch =")}return { shownThreadId, activeThreadEpoch, pickAtSend };`,
      { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } },
    ).outputText;
    const captured = new Function(...Object.keys(scope), read)(...Object.values(scope));
    await assert.rejects(send({ ...captured, startsChat: true, chat: null }), /Not sent/);
    assert.equal(checkpoint(), CLOUD);
  } finally {
    reservations.releasePreStreamRunReservation(token);
  }
});

test("a message sent before a quick Cancel is still for the cancelled model", async () => {
  const { pickerOfPreStreamRun, reservePreStreamRun, releasePreStreamRunReservation } = await import(
    "../src/features/chat/utils/pre-stream-run-reservation.ts"
  );
  const token = reservePreStreamRun(["chat-a"], { usesLocalModel: false, picker: store.getState() as never });
  assert.ok(token);
  store.setState({ ...pick("failed"), modelLoading: false });
  await assert.rejects(send({ pickAtSend: pickerOfPreStreamRun(["chat-a"])?.localPick }), /Not sent/);
  releasePreStreamRunReservation(token);
  store.getState().setCheckpoint(CLOUD);
  assert.equal(await send(), CLOUD, "a message sent after it goes where the box says");
});

test("with only local models a message does not wait for the checks before a load", async () => {
  for (const selected of [OLD, ""]) {
    store.getState().setCheckpoint(selected);
    store.setState({ ...pick("loading"), modelLoading: false });
    assert.equal(await send(), OLD);
  }
  store.setState({ ...pick("failed"), modelLoading: false });
  assert.equal(await send({ pickAtSend: pick("loading").localPick }), OLD, "nor is it held back by a quick Cancel");
});

test("a chat that kept its connected model is not held back by a pick in another chat", async () => {
  const cloudChat = { modelId: CLOUD, createdAt: 1 };
  for (const threadId of ["chat-b", null]) {
    store.setState({ ...pick("loading", { threadId }), modelLoading: true });
    assert.equal(await send({ chat: cloudChat }), CLOUD, "it does not even wait for the load");
    for (const selected of [CLOUD, ""]) {
      store.getState().setCheckpoint(selected);
      store.setState({ ...pick("loading", { threadId }), modelLoading: true });
      later(() => {
        failed({ threadId });
        store.getState().setCheckpoint(CLOUD);
      });
      assert.equal(await send({ chat: cloudChat }), CLOUD, `${threadId} ${selected}`);
    }
  }
  store.setState({ ...pick("loading", { threadId: "chat-b" }), modelLoading: true });
  later(() => failed({ threadId: "chat-b" }));
  await assert.rejects(send(), /Not sent/, "a local chat does not go there by itself");
  store.getState().setCheckpoint(CLOUD);
  failed();
  store.setState({ modelLoading: true });
  later(() => store.setState({ modelLoading: false }));
  assert.equal(await send(), CLOUD, "an earlier failed pick is over");
});

const sendsAtOnce = async (options: Record<string, unknown>, threadId: string | null) => {
  const fails = later(() => failed({ threadId }));
  try {
    return await send(options);
  } finally {
    clearTimeout(fails);
  }
};

test("a pick in the chat on screen is not for a message of another chat", async () => {
  const cloudChat = { modelId: CLOUD, createdAt: 1 };
  store.setState({ ...pick("loading", { threadId: "chat-b" }), activeThreadId: "chat-b" });
  assert.equal(await sendsAtOnce({ chat: cloudChat }, "chat-b"), CLOUD);
  store.setState({ modelLoading: false });
  later(() => failed({ threadId: "chat-b" }));
  await assert.rejects(send({ options: { side: {} }, resolvedThreadId: "side" }), /Not sent/, "a side chat shares the picker");
  assert.equal(checkpoint(), "");
  pickedByHand("side", CLOUD);
  intent = persistChatModelSelection.intent();
  store.getState().setCheckpoint(CLOUD);
  store.setState({ ...pick("loading", { threadId: null }), activeThreadId: null });
  later(() => failed({ threadId: null }));
  await assert.rejects(send({ options: { side: {} }, resolvedThreadId: "side", chat: null }), /Not sent/, "also beside New chat");
});

test("a temporary chat of a connected model keeps it, though it is not saved", async () => {
  const other = { ...pick("loading", { threadId: "chat-b" }), modelLoading: true };
  const claim = (modelId: string) => ({ modelId, createdAt: 200 });
  const temporary = { chat: null, resolvedThreadId: "temporary" };
  store.setState(other);
  assert.equal(await sendsAtOnce({ ...temporary, creationClaim: claim(CLOUD) }, "chat-b"), CLOUD, "its first message");
  pickedByHand("temporary", CLOUD);
  assert.equal(await sendsAtOnce(temporary, "chat-b"), CLOUD);
  store.setState({ ...pick("loading", { threadId: null }), modelLoading: true });
  assert.equal(await sendsAtOnce({ ...temporary, creationClaim: claim(NEW) }, null), CLOUD, "nor is a pick made in New chat later its own");

  store.setState({ ...pick("loading", { threadId: "temporary" }), modelLoading: true });
  later(() => failed({ threadId: "temporary" }));
  intent = persistChatModelSelection.intent();
  await assert.rejects(send(temporary), /Not sent/, "a pick made in it still counts");
  store.getState().setCheckpoint(CLOUD);
  store.setState({ ...pick("loading", { threadId: null }), modelLoading: true });
  later(() => failed({ threadId: null }));
  await assert.rejects(send({ chat: null, resolvedThreadId: "new", creationClaim: claim(NEW) }), /Not sent/);
  store.getState().setCheckpoint(CLOUD);
  store.setState(other);
  later(() => failed({ threadId: "chat-b" }));
  await assert.rejects(send({ chat: null, resolvedThreadId: "local", creationClaim: claim(OLD) }), /Not sent/, "a local one does not go there by itself");
});

test("a model picked in New chat is for the chat started with it, and that chat is saved with it", async () => {
  const savedWith = () => {
    let modelId = "";
    createCallback(composerCallbackJs("sendReservedComposer"), {
      aui: { threads: () => ({}), composer: () => ({ getState: () => ({ text: "" }), send() {} }) },
      reservePreStreamRun: () => Symbol("reservation"),
      preStreamThreadIds: ["new"],
      parseExternalModelId,
      useChatRuntimeStore: store,
      preStreamRunReservationRef: {},
      cancelAudioUpload() {},
      captureUnsent() {},
      claimThreadCreation: (_ids: string[], claim: { modelId: string }) => { modelId = claim.modelId; },
      projectScope: null,
      formRef: {},
      submittedChoice: {},
      ...typedSites, siteChoice: { current: { key: "chat", text: "", sites: [] } }, threadListItemId: "chat",
      armJustSent() {},
    })();
    return modelId;
  };
  store.setState(pick("loading", { threadId: null }));
  assert.equal(savedWith(), NEW);
  later(() => failed({ threadId: null }));
  await assert.rejects(send({ chat: { modelId: NEW, createdAt: 101 } }), /Not sent/);
  store.getState().setCheckpoint(CLOUD);
  assert.equal(savedWith(), CLOUD);
  store.setState(pick("loading", { threadId: "chat-b" }));
  assert.equal(savedWith(), CLOUD);
});

test("a character's own model answers, and its fallback is not the connected model", async () => {
  character = () => ({ answers: OLD });
  later(failed);
  assert.equal(await send(), OLD);
  character = () => ({ answers: CLOUD });
  store.setState({ ...pick("loading"), modelLoading: true });
  later(failed);
  assert.equal(await send(), CLOUD);
  character = () => ({ answers: null });
  store.setState({ ...pick("loading"), modelLoading: true });
  later(failed);
  await assert.rejects(send(), /Not sent/);
  store.getState().setCheckpoint(CLOUD);
  assert.equal(await send(), CLOUD, "#23285: without a missed pick it falls back to the chat's model");
});

test("queued and Compare messages bring their own model", async () => {
  const queued = { params: { checkpoint: CLOUD } };
  later(failed);
  assert.equal(await send({ queuedRunSettings: queued }), CLOUD);
  store.setState({ ...pick("loading"), modelLoading: true });
  later(failed);
  assert.equal(await send({ options: { pairId: "pair", modelType: "model1" } }), CLOUD);
});

test("queued follow-ups defer and stop for preflight only in the chat that picked the model", async () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const [, defers] = thread.match(/let deferModelResolution =([\s\S]*?);\n/) ?? [];
  const [, stops] = thread.match(/const pickBeingChecked =([\s\S]*?);\n/) ?? [];
  const scope = {
    parseExternalModelId,
    ...await import("../src/features/chat/utils/pre-stream-run-reservation.ts"),
    initialRunningThreadIds: ["chat-a"],
    target: { getRunningThreadIds: () => ["chat-a"] },
  };
  const check = new Function(...Object.keys(scope), "chatStateAtQueueStart", "currentQueueSettings",
    `return [${defers}, ${stops}]`);
  store.setState({ modelLoading: false });
  for (const threadId of ["chat-b", "chat-a", null]) {
    store.setState(pick("loading", { threadId }));
    const own = threadId === "chat-a";
    assert.deepEqual(check(...Object.values(scope), store.getState(), store.getState()), [own, own]);
  }
});

test("Retry beside New chat ignores its restored default until an explicit pick", async () => {
  const side = { options: { side: {} }, resolvedThreadId: "side-retry", chat: null,
    messages: [{ role: "user", id: "held-question" }] };
  store.setState({ ...pick("loading", { threadId: null }), activeThreadId: null });
  later(() => failed({ threadId: null }));
  await assert.rejects(send(side), /Not sent/);
  assert.equal(checkpoint(), "");
  store.getState().setCheckpoint(CLOUD);
  await assert.rejects(send(side), /Not sent/);
  store.getState().setCheckpoint(CLOUD);
  persistChatModelSelection.noteUnsent(store.getState().activeThreadEpoch as number, CLOUD);
  assert.equal(await send(side), CLOUD);
});

test("a second click on the same model belongs to the second chat", async () => {
  store.setState({ activeThreadId: "chat-b", modelLoading: false });
  await trackLocalPick({ id: NEW }, async () => {
    assert.equal((store.getState().localPick as { threadId: string }).threadId, "chat-b");
    later(() => failed({ threadId: "chat-b" }));
    await assert.rejects(send({ resolvedThreadId: "chat-b", chat: { modelId: CLOUD, createdAt: 1 } }), /Not sent/);
  }, true);
});

test("a pick counts from the click on, and every way out of the click's own checks ends it", async () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const from = page.indexOf("      const userPick = !meta?.adoptOnly;");
  const click = ts.transpileModule(`return (value, meta) => {\n${page.slice(from, page.indexOf("\n    },\n    [\n", from))}\n};`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText;
  const picksMade = { current: 0 };
  const run = (stageOrLoad: () => Promise<void>, readThread = async (): Promise<unknown> => null, meta: object = {}) => {
    store.getState().setCheckpoint(CLOUD);
    store.setState({ localPick: null, modelLoading: false, activeThreadId: "chat-a" });
    const scope = {
      stageOrLoad,
      trackLocalPick,
      wantsDownloadManagerStaging,
      store: store.getState(),
      isSameLoadedModel: false,
      localPicksInFlightRef: { current: 0 },
      userPickCountRef: picksMade,
      readModelLoadEpochs: () => ({ intent: 0 }),
      resolvePickConfig: async () => null,
      view: { mode: "single" },
      activeThreadId: "chat-a",
      getStoredChatThread: readThread,
    };
    const returned = new Function(...Object.keys(scope), click)(...Object.values(scope))(NEW, { ggufVariant: "Q4_K_M", ...meta });
    void returned?.catch?.(() => undefined);
    return (store.getState().localPick as { state: string } | null)?.state;
  };
  const load = (ends: () => void) => () =>
    trackLocalPick({ id: NEW, ggufVariant: "Q4_K_M" }, async () => {
      await new Promise((resolve) => setTimeout(resolve, 5));
      ends();
    });
  const slowRead = () => new Promise((resolve) => setTimeout(resolve, 20));

  assert.equal(run(load(() => store.getState().setCheckpoint(NEW)), slowRead), "loading");
  assert.equal(await send(), NEW, "sent right after the click");

  assert.equal(run(load(() => {}), slowRead), "loading");
  later(() => store.setState({ activeThreadId: "chat-b" }));
  await assert.rejects(send(), /Not sent/, "the load failed");

  const laterPick = async () => void (picksMade.current += 1);
  for (const [stage, read] of [[async () => {}, slowRead], [async () => {}, laterPick]] as const) {
    run(stage, read);
    await assert.rejects(send(), /Not sent/, "declined, or given up for a later pick");
  }

  let moved = "";
  run(async () => {
    await trackLocalPick({ id: NEW, ggufVariant: "Q4_K_M" }, async () => {
      moved = (store.getState().localPick as { threadId: string }).threadId;
    });
  }, async () => store.setState({ activeThreadId: "chat-b" }));
  await new Promise((resolve) => setTimeout(resolve, 5));
  assert.equal(moved, "chat-a", "it stays the pick of the chat it was made in");
  assert.equal(run(async () => {}, slowRead, { adoptOnly: true }), undefined);

  const hub = { source: "hub", isGguf: true };
  assert.equal(run(load(() => store.getState().setCheckpoint(NEW)), slowRead, { ...hub, isDownloaded: true }), "loading");
  assert.equal(await send(), NEW, "it is on the computer");

  const stageAt = page.indexOf("async (pick: SelectedModelInput & {");
  const stage = ts.transpileModule(`return ${page.slice(stageAt, page.indexOf(",\n    [selectModel, loadingModel", stageAt))};`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText;
  let waiting: { originCheckpoint: string } | null = null;
  const stageScope = {
    stagePickRef: { current: 0 },
    wantsDownloadManagerStaging,
    engramSwitchNeedsDownload: async () => true,
    readModelLoadEpochs: () => ({ intent: 0 }),
    userPickCountRef: picksMade,
    useChatRuntimeStore: store,
    dismissStartToastsForModelSelection: () => {},
    chatContextKey: "",
    setPendingHubAutoLoad: (next: (current: null) => typeof waiting) => void (waiting = next(null)),
  };
  const stageOrLoad = new Function(...Object.keys(stageScope), stage)(...Object.values(stageScope));
  for (const [isDownloaded, noted, what] of [
    [false, undefined, "nothing or only a part of it is on the computer"],
    [true, "loading", "only its Engram table is missing"],
  ] as const) {
    waiting = null;
    assert.equal(run(stageOrLoad, slowRead, { ...hub, isDownloaded }), noted);
    assert.equal(await send(), CLOUD, what);
    await slowRead();
    assert.equal(waiting?.["originCheckpoint"], checkpoint(), "it still loads by itself after the download");
  }
});

test("another quant of the loaded model counts as loaded only once it is the one selected", async () => {
  const select = store.getState().setCheckpoint as (id: string, variant?: string | null) => void;
  for (const [variant, works] of [["Q8_0", false], ["Q8_0", true]] as const) {
    select(OLD, "Q4_K_M");
    store.setState({ localPick: null, modelLoading: false });
    const picked = trackLocalPick({ id: OLD, ggufVariant: variant }, async () => {
      store.setState({ modelLoading: true });
      await new Promise((resolve) => setTimeout(resolve, 20));
      if (works) select(OLD, variant);
    }).then(() => store.setState({ modelLoading: false }));
    const sent = send({ pickAtSend: null });
    if (works) assert.equal(await sent, OLD);
    else await assert.rejects(sent, /Not sent: old-GGUF did not load/);
    await picked;
    assert.equal((store.getState().localPick as { state: string }).state, works ? "loaded" : "failed");
  }
});

test("a pick keeps what came of its load, and a newer pick or a running load wins over it", async () => {
  const state = () => (store.getState().localPick as { id: string; state: string } | null)?.state;
  await trackLocalPick({ id: NEW }, async () => {
    assert.equal(state(), "loading");
    store.getState().setCheckpoint(NEW);
    endLocalPick();
    store.getState().setCheckpoint(CLOUD);
  });
  assert.equal(state(), "loaded", "the page went back to a connected model for another chat");
  await assert.rejects(trackLocalPick({ id: NEW }, () => Promise.reject(new Error("no memory"))), /no memory/);
  assert.equal(state(), "failed");

  await trackLocalPick({ id: NEW }, async () => {
    endLocalPick();
    assert.equal(state(), "failed", "a connected model picked over it ends it at once");
  });

  let finish = () => {};
  const first = trackLocalPick({ id: NEW }, async () => {
    store.setState({ loadingModelPick: { id: NEW } });
    await new Promise<void>((resolve) => { finish = resolve; });
    store.getState().setCheckpoint(NEW);
    store.setState({ loadingModelPick: null });
  });
  await trackLocalPick({ id: NEW }, async () => {});
  assert.equal(state(), "loading", "a second click on the loading model changes nothing");
  await trackLocalPick({ id: OLD, adoptOnly: true }, async () => {});
  assert.equal(state(), "loading");
  finish();
  await first;
  assert.equal(state(), "loaded");
});
