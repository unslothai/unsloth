// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { MessageRepository } from "@assistant-ui/core/internal";
import { claimGroupRound, watchGroupRound } from "../src/features/characters/chat/group-round-pending.ts";
import { revisionOf } from "../src/features/chat/utils/saved-context-usage.ts";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import {
  changeSplit,
  focusPane,
  focusedProjectId,
  mainThreadId,
  retainSavedDraft,
  useChatSplitStore,
} from "../src/features/chat/stores/chat-split-store.ts";
import {
  isRunStarting,
  findPreStreamRunReservation,
  subscribePreStreamRunReservations,
  releasePreStreamRunReservation,
  reservePreStreamRun,
} from "../src/features/chat/utils/pre-stream-run-reservation.ts";
import { isAsleep } from "../src/features/chat/utils/chat-sleep.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const chat = (threadId: string) => ({
  threadId,
  projectId: null,
  title: threadId,
});

function runtime(active: string | null) {
  useChatSplitStore.setState(useChatSplitStore.getInitialState());
  return {
    activeThreadId: active,
    runningByThreadId: {} as Record<string, boolean>,
    setActiveThreadId(id: string | null) {
      this.activeThreadId = id;
    },
  };
}

test("a split cannot close or switch chats between group replies", () => {
  const store = runtime("A");
  changeSplit(store, chat("B"));
  const unmount = watchGroupRound("B")!;
  const hide = watchGroupRound("B")!;
  const release = claimGroupRound("B", "first")!;
  try {
    assert.equal(claimGroupRound("B", "first"), null);
    assert.equal(changeSplit(store, null), false);
    assert.equal(changeSplit(store, chat("C")), false);
  } finally {
    release(true);
    hide();
  }
  assert.equal(claimGroupRound("B", "first"), null);
  const finishNext = claimGroupRound("B", "second")!;
  release();
  assert.equal(changeSplit(store, null), false);
  finishNext();
  unmount();
  assert.equal(changeSplit(store, chat("C")), true);
});

test("a thread saved by adding documents cannot open beside its own draft", () => {
  const store = runtime(null);
  useChatSplitStore.setState({ draftId: "A" });
  assert.equal(changeSplit(store, chat("A")), false);
  assert.equal(changeSplit(store, chat("B")), true);
  focusPane(store, true);
  assert.equal(changeSplit(store, chat("A")), false);
  assert.equal(store.activeThreadId, "B");
});

test("a parked send keeps the split open until cancelled or dispatched", () => {
  const store = runtime("A");
  changeSplit(store, chat("B"));
  useChatSplitStore.setState({ cancelParked: () => assert.fail("ordinary close cancelled the send") });
  assert.equal(changeSplit(store, null), false);
  assert.equal(changeSplit(store, chat("C")), false);
  useChatSplitStore.setState({ cancelParked: null });
  assert.equal(changeSplit(store, null), true);
});

test("container auto-selection waits for a confirmed unbound chat", async () => {
  const code = readSrc("features/chat/components/openai-code-exec-section.tsx");
  const start = code.indexOf("const load = async");
  const load = new Function("getStoredChatThreadReadResult", "updateStoredChatThread", "setBinding",
    `const activeThreadId = "B", candidate = "newest"; let revision = 0;
     ${code.slice(start, code.indexOf("void load();", start))} return load;`);
  const writes: string[] = [];
  const read = (cacheable: boolean, id?: string) => load(
    async () => ({ cacheable, thread: { openaiCodeExecContainerId: id } }),
    (thread: string) => writes.push(thread),
    () => {},
  )();
  await read(true, "previous");
  await read(false);
  assert.deepEqual(writes, []);
  await read(true);
  assert.deepEqual(writes, ["B"]);
});

test("a project move updates only the main chat still shown when the move finishes", async () => {
  const sidebar = readSrc("components/app-sidebar.tsx");
  const code = sidebar.slice(sidebar.indexOf("async function moveChatToProject("), sidebar.indexOf("function clearChatNotifications("));
  for (const type of ["single", "compare"]) for (const next of ["A", "C"]) {
    const store = runtime(type === "single" ? "A" : null);
    const location = { pathname: "/chat", search: { compare: "A" } };
    const updates: string[] = [];
    const move = new Function("router", "moveChatItemToProject", "useChatRuntimeStore", "useChatSplitStore", "mainThreadId",
      stripTypeScriptTypes(code) + ";return moveChatToProject;")(
      { state: { location } }, async () => {
        if (type === "single") store.activeThreadId = next;
        else location.search.compare = next;
      },
      { getState: () => ({ ...store, setActiveProjectId: (id: string) => updates.push(id) }) },
      useChatSplitStore, mainThreadId,
    );
    if (type === "single") changeSplit(store, chat("B"));
    assert.equal(await move({ id: "A", projectId: null, type }, "P"), true);
    assert.deepEqual(updates, next === "A" ? ["P"] : []);
  }
});

test("New Chat follows the focused project even when the second chat has none", () => {
  for (const projectId of ["beta", null]) {
    const store = runtime("A");
    changeSplit(store, { ...chat("B"), projectId });
    focusPane(store, true);
    assert.equal(focusedProjectId(store.activeThreadId, "alpha"), projectId);
    focusPane(store, false);
    assert.equal(focusedProjectId(store.activeThreadId, "alpha"), "alpha");
  }
});

test("focus changes the settings owner but not the route or a materialized draft", () => {
  for (const id of [null, "A", "__LOCALID_saved"]) {
    const store = runtime(id);
    if (id) assert.equal(changeSplit(store, chat(id)), false);
    assert.ok(changeSplit(store, chat("B")));
    focusPane(store, true);
    focusPane(store, true);
    assert.equal(store.activeThreadId, "B");
    assert.equal(
      mainThreadId(store.activeThreadId, useChatSplitStore.getState()),
      id,
    );
    if (id) assert.equal(changeSplit(store, chat(id)), false);
    assert.ok(changeSplit(store, chat("C")));
    assert.equal(store.activeThreadId, id);
    focusPane(store, true);
    assert.ok(changeSplit(store, null));
    assert.equal(store.activeThreadId, id);
  }
});

test("saving a draft while the split owns focus updates only the return address", () => {
  const store = runtime(null);
  changeSplit(store, chat("B"));
  focusPane(store, true);
  retainSavedDraft(store.activeThreadId, "A");
  retainSavedDraft(store.activeThreadId, "late");
  assert.equal(store.activeThreadId, "B");
  assert.equal(mainThreadId("B", useChatSplitStore.getState()), "A");
  focusPane(store, false);
  assert.equal(store.activeThreadId, "A");
});

test("leaving the split does not undo a newer navigation", () => {
  const store = runtime("A");
  changeSplit(store, chat("B"));
  focusPane(store, true);
  store.setActiveThreadId("C");
  focusPane(store, false);
  assert.equal(store.activeThreadId, "C");
  assert.equal(useChatSplitStore.getState().returnTo, undefined);
});

test("visiting a running split chat in the main pane keeps route synchronization", () => {
  const store = runtime("A");
  changeSplit(store, chat("B"));
  focusPane(store, true);
  store.runningByThreadId.B = true;
  assert.equal(changeSplit(store, null), false);
  focusPane(store, false);
  store.setActiveThreadId("B");
  assert.equal(mainThreadId("B", useChatSplitStore.getState()), "B");
  assert.match(readSrc("features/chat/chat-page.tsx"), /const splitOwnsFocus = contextThreadId !== activeThreadId;/);
});

test("the first send owns its settings until the draft gets a saved ID", () => {
  const token = reservePreStreamRun(["local"], { usesLocalModel: false });
  assert.ok(token);
  try {
    assert.ok(isRunStarting(null));
    assert.ok(isRunStarting("local"));
    assert.ok(!isRunStarting("other"));
  } finally {
    releasePreStreamRunReservation(token);
  }
  assert.ok(!isRunStarting(null));
});

test("a delayed first send keeps its own settings after the other chat gets focus", () => {
  const store = runtime(null);
  let released = false;
  let listener: ((state: typeof store, prev: typeof store) => void) | undefined;
  const { useBoundRun } = loadWithStubs<typeof import("../src/features/chat/use-bound-run.ts")>(
    new URL("../src/features/chat/use-bound-run.ts", import.meta.url),
    {
      react: { useMemo: (create: Function) => create(), useEffect: () => {} },
      "./stores/chat-runtime-store": {
        useChatRuntimeStore: {
          getState: () => store,
          subscribe(fn: typeof listener) {
            listener = fn;
            return () => { listener = undefined; };
          },
        },
        withChatOwnedSettings: () => ({}),
      },
      "./stores/compare-settings-store": { chatOwnedSamplingKeys: () => [], withChatMaxTokens: () => ({ params: { checkpoint: "draft" } }) },
      "./utils/chat-model-selection-persistence": { persistChatModelSelection: { intent: () => 1 } },
      "./utils/pre-stream-run-reservation": { findPreStreamRunReservation, subscribePreStreamRunReservations },
      "./utils/queued-chat-run-settings": {
        consumeQueuedChatRunSettings: () => null,
        discardQueuedChatRunSettings: () => { released = true; },
        snapshotQueuedChatRunSettings: (state: object) => state,
        registerQueuedChatRunSettings: (ids: string[]) => { assert.deepEqual(ids, ["local"]); return 1; },
      },
    },
  );
  const draft = useBoundRun(null, "local");
  draft.capture(false);
  changeSplit(store, chat("B"));
  focusPane(store, true);
  assert.ok(draft.has(null) && draft.has("local") && !draft.has("B"));
  draft.bind();
  assert.equal(draft.bound()?.params.checkpoint, "draft");
  assert.equal(draft.bound()?.interactive, true);
  const token = reservePreStreamRun(["local"])!;
  draft.release();
  assert.equal(released, false);
  releasePreStreamRunReservation(token);
  assert.equal(released, true);

  store.activeThreadId = "local";
  const send = useBoundRun("local");
  const saving = reservePreStreamRun(["local"])!;
  send.capture();
  send.protectStart();
  const prev = { ...store };
  store.activeThreadId = "B";
  listener!(store, prev);
  assert.equal(listener, undefined);
  assert.equal(send.bound()?.params.checkpoint, "draft");
  assert.equal(send.forThread("local"), send.bound());
  assert.equal(send.forThread("B"), null);
  releasePreStreamRunReservation(saving);
  send.release();

  let running = true;
  let notify!: () => void;
  const source = useBoundRun("B");
  source.capture(true, {
    getState: () => ({ isRunning: running }),
    subscribe(fn: () => void) { notify = fn; return () => {}; },
  } as Parameters<typeof source.capture>[1]);
  focusPane(store, false);
  const mirror = useBoundRun("B");
  mirror.capture();
  assert.ok(mirror.has("B"));
  running = false;
  notify();
  assert.ok(mirror.has("B"));
  const later = useBoundRun("B");
  later.capture();
  assert.ok(!later.has("B"));
});

test("a pending send or live reply blocks both close and replacement", () => {
  const store = runtime("A");
  changeSplit(store, chat("B"));
  const token = reservePreStreamRun(["B"]);
  assert.ok(token);
  try {
    for (const next of [null, chat("C")])
      assert.equal(changeSplit(store, next), false);
  } finally {
    releasePreStreamRunReservation(token);
  }
  useChatSplitStore.setState({ runtimeRunning: true });
  for (const next of [null, chat("C")])
    assert.equal(changeSplit(store, next), false);
  useChatSplitStore.setState({ runtimeRunning: false });
  store.runningByThreadId.B = true;
  for (const next of [null, chat("C")])
    assert.equal(changeSplit(store, next), false);
  assert.equal(useChatSplitStore.getState().split?.threadId, "B");
  store.runningByThreadId.B = false;
  assert.ok(changeSplit(store, null));
});

test("the split uses its own thread and leaves global syncs to the main runtime", () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  assert.match(
    provider,
    /!splitPane && \(\s*<>[\s\S]*?<ThreadScopedSettingsSync[\s\S]*?<ThreadContextUsageRecount[\s\S]*?<\/>/,
  );
  const pane = readSrc("features/chat/split-chat-pane.tsx");
  assert.doesNotMatch(pane, /useNativeFileDrop/);
  assert.match(pane, /NativeAttachmentTargetContext\.Provider value=\{\{ key: attachmentTargetKey, threadId \}\}/);
  assert.match(
    provider,
    /splitPane \? backgroundRuns : splitThreads[\s\S]*?registerRecoveredRunStop\(id, \(\) => source\.cancelRun\(\), \{\s*fallback: true,\s*messageId: source\.getState\(\)\.messages\.at\(-1\)\?\.id,\s*\}\)[\s\S]*?source\.export\(\)[\s\S]*?local\.import\([\s\S]*?source\.subscribe\(mirror\)/,
  );
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /overlayRef\.current\?\.closest\("\.aui-thread-root"\)/);
  assert.match(pane, /splitPane=\{true\}/);
  assert.match(pane, /targetThreadId=\{split.threadId\}/);
  assert.match(pane, /syncActiveThreadId=\{false\}/);
  assert.match(provider, /backgroundedRef.current = passive;/);
  assert.match(provider, /backgrounded=\{passive\}/);
});

test("only a response in the watched history can block remote changes", () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  const code = provider.slice(provider.indexOf("const editingReply ="), provider.indexOf("const recoverCurrentThread ="));
  const editing = new Function("useChatRuntimeStore", "aui", stripTypeScriptTypes(code) + ";return editingReply;")(
    { getState: () => ({ editingMessageId: "B1" }) },
    { thread: () => ({ getState: () => ({ messages: [{ id: shown }] }) }) },
  );
  let shown = "A1";
  assert.equal(editing(), null);
  shown = "B1";
  assert.equal(editing(), "B1");
});

test("materializing a document draft does not replace the parked project composer", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const landing = page.slice(page.indexOf("function ProjectLanding("));
  const selector = landing.match(/const unsent = useAuiState\(([\s\S]*?)\);/)![1];
  const unsent = new Function("activeThreadId", "return (" + selector.trim().replace(/,$/, "") + ")")("draft");
  const threadListItem = { remoteId: "draft" };
  assert.equal(unsent({ threadListItem, thread: { messages: [] } }), true);
  assert.equal(unsent({ threadListItem, thread: { messages: [{}] } }), false);
  assert.match(landing, /if \(unsent\) return;[\s\S]*?setPendingNewThreadId\(activeThreadId\)/);
});

test("the split waits for the requested chat, with a retry instead of a bootstrap draft", () => {
  const pane = readSrc("features/chat/split-chat-pane.tsx");
  const selector = pane.match(/const ready = useAuiState\(([\s\S]*?)\);/)![1];
  const ready = new Function("split", "return (" + selector.trim().replace(/,$/, "") + ")")(chat("B"));
  for (const remoteId of [undefined, "A", "B"]) {
    for (const isLoading of [false, true]) {
      assert.equal(ready({ threadListItem: { remoteId }, thread: { isLoading } }), remoteId === "B" && !isLoading);
    }
  }
  assert.match(pane, /onClick=\{retry\}[\s\S]*?!ready \?[\s\S]*?<Thread hideWelcome/);
});

test("a mirror cannot delete a message on an idle branch until streaming ends", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const code = thread.slice(thread.indexOf("function useDeleteMessage()"), thread.indexOf("const DeleteMessageButton: FC"));
  const state = { threadListItem: { remoteId: "B", id: "local" }, message: { id: "old" }, thread: { isRunning: false } };
  const read = new Function("useAui", "useAuiState", "useChatSplitStore", "useResearchMessageRunId", "useOwnsResearchMessage",
    stripTypeScriptTypes(code) + ";return useDeleteMessage;")(
    () => ({}), (select: (s: typeof state) => unknown) => select(state),
    (select: (s: ReturnType<typeof useChatSplitStore.getState>) => unknown) => select(useChatSplitStore.getState()),
    () => null, () => false,
  );
  for (const mirroredThreadId of ["A", "B", null]) {
    useChatSplitStore.setState({ mirroredThreadId });
    assert.equal(read().isRunning, mirroredThreadId === "B");
  }
});

test("mirroring follows live updates without undoing a branch selection", () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  const start = provider.indexOf("const mirror = () =>");
  const selected = provider.lastIndexOf("let lastSourceHead", start);
  const code = provider.slice(selected < 0 ? start : selected, provider.indexOf("const unsubscribe = source.subscribe", start));
  const source = new MessageRepository();
  const local = new MessageRepository();
  const connect = (previous?: { lastSourceHead: string; branched: boolean }) =>
    new Function("source", "local", "releaseIfIdle", "revisionOf", "previous", stripTypeScriptTypes(code) + ";return mirror;")(
    source, {
      export: () => local.export(),
      import: (data: ReturnType<MessageRepository["export"]>) => {
        local.clear();
        local.import(data);
      },
      getState: () => ({ messages: local.getMessages() }),
    }, () => {}, revisionOf, previous,
  );
  let mirror = connect();
  const add = (id: string, parentId: string | null) => {
    source.addOrUpdateMessage(parentId, {
      id, role: "user", createdAt: new Date(0), content: [{ type: "text", text: id }],
      metadata: { custom: {} }, attachments: [],
    });
    source.resetHead(id);
    mirror();
  };
  add("old", null);
  add("live", null);
  assert.equal(local.headId, "live");
  local.switchToBranch("old");
  local.addOrUpdateMessage(null, {
    id: "old", role: "user", createdAt: new Date(0), content: [{ type: "text", text: "edited" }],
    metadata: { custom: { revision: 1 } }, attachments: [],
  });
  mirror();
  assert.equal(local.headId, "old");
  assert.deepEqual(local.getMessages()[0].content, [{ type: "text", text: "edited" }]);
  mirror = connect({ lastSourceHead: "live", branched: true });
  mirror();
  assert.equal(local.headId, "old");
  local.switchToBranch("live");
  add("next", "live");
  assert.equal(local.headId, "next");
  local.switchToBranch("old");
  local.addOrUpdateMessage("old", {
    id: "reply", role: "user", createdAt: new Date(0), content: [{ type: "text", text: "follow-up" }],
    metadata: { custom: {} }, attachments: [],
  });
  local.resetHead("reply");
  add("delta", "next");
  assert.equal(local.headId, "reply");
  local.switchToBranch("live");
  add("done", "delta");
  assert.equal(local.headId, "done");
  local.switchToBranch("old");
  assert.equal(local.headId, "reply");
});

test("the focused provider owns the browser context and the only open picker", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /!splitFocused && contextMeter/);
  assert.match(page, /<SplitChatPane\s[^>]+>[^]*?\{splitFocused && contextMeter\}/);
  assert.match(page, /!splitFocused && <WorkspaceBridges \/>/);
  assert.ok(page.includes('<SplitBrowserHost overlay={showBrowserOverlay} />'));
  assert.ok(page.includes('!target.closest(\'[data-testid="split-pane-close"]\')'));
  assert.match(page, /function SplitBrowserHost\([^]*?useBrowserChatHost\(active, overlay\)[^]*?return active \? <><ChatFilesBridge \/><WorkspaceBridges \/>/);
  assert.match(page, /id: inactiveChat\?\.modelId/);
  assert.match(page, /composerPickerSource = splitFocused \? passivePicker : focusedPicker/);
  assert.match(page, /value=\{splitFocused \? focusedPicker : passivePicker\}/);
});

test("bulk history updates close an archived pane but stale reads cannot replace a newer row", async () => {
  const store = runtime("A");
  const split = chat("B");
  changeSplit(store, split);
  const pane = readSrc("features/chat/split-chat-pane.tsx");
  const body = pane.slice(pane.indexOf("const close ="), pane.indexOf("const unwatch ="));
  let reads = 0;
  let provisional = true;
  const update = new Function(
    "isChatThreadDeleted", "isAsleep", "split", "useChatSplitStore", "useChatRuntimeStore", "changeSplit", "getStoredChatThreadReadResult",
    `const setPendingClose = () => {}; const {threadId, title} = split; const subscribeChatHistoryUpdated = fn => fn; ${body} return stop;`,
  )(() => provisional, isAsleep, split, useChatSplitStore, { getState: () => store }, changeSplit, async () => {
    reads++;
    return { thread: provisional ? undefined : { id: "B", archived: true } };
  });
  await update({ coalesce: true });
  assert.equal(reads, 0);
  await update({});
  assert.equal(useChatSplitStore.getState().split?.threadId, "B");
  provisional = false;
  const stale = update({});
  await update({ thread: { id: "B", title: "Renamed" } });
  await stale;
  assert.equal(useChatSplitStore.getState().split?.title, "Renamed");
  await update({ thread: { id: "B", sleepUntil: Date.now() - 1000 } });
  assert.equal(useChatSplitStore.getState().split?.threadId, "B");
  let cancelled = false;
  useChatSplitStore.setState({ cancelParked() {
    cancelled = true;
    useChatSplitStore.setState({ cancelParked: null });
  } });
  await update({});
  assert.equal(cancelled, true);
  assert.equal(useChatSplitStore.getState().split, null);
  for (const target of [{ sleepUntil: Date.now() + 60_000 }, { sleepEvent: "run" }]) {
    changeSplit(store, split);
    await update({ thread: { id: "B", ...target } });
    assert.equal(useChatSplitStore.getState().split, null);
  }
});

test("opening the second pane never replaces the base wrapper", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const sameChat = page.match(/const sameChat = (.*chatSplit.*);/)![1];
  const duplicate = new Function("active", "baseBackgrounded", "chatSplit", "mainId", "return " + sameChat);
  assert.equal(duplicate(false, false, chat("A"), "A"), false);
  assert.equal(duplicate(true, true, chat("A"), "A"), false);
  assert.equal(duplicate(true, false, chat("A"), "A"), true);
  assert.match(page, /data-chat-split-root=""[\s\S]{0,200}: "contents"/);
  assert.doesNotMatch(
    page,
    /\{splitShown \? \(\s*<div[^>]*data-chat-split-root/,
  );
});

test("only an unchanged draft in the still-focused composer submits after handoff", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const effect = thread.slice(thread.indexOf("const pending = focusSubmit.current;"), thread.indexOf("}, [composerIdentity, composerText, settingsBlocked"));
  const run = new Function("focusSubmit", "formRef", "inputRef", "document", "submitIntentRef", "settingsBlocked", "composerIdentity", "composerText", "splitOpen", effect);
  for (const [id, text, focused, count] of [["B", "draft", true, 1], ["A", "draft", true, 0], ["B", "changed", true, 0], ["B", "draft", false, 0]] as const) {
    const pending = { current: { id: "B", text: "draft", intent: "default" } };
    const input = {};
    let sent = 0;
    const resume = (blocked: boolean) => run(pending, { current: { requestSubmit: () => sent++ } }, { current: input }, { activeElement: focused ? input : null }, {}, blocked, id, text, true);
    resume(true);
    assert.equal(sent, 0);
    resume(false);
    resume(false);
    assert.equal(sent, count);
  }
});

test("a header drop waits for the receiving chat's settings before reading a file", async () => {
  const source = readSrc("components/assistant-ui/thread.tsx");
  const hook = source.slice(source.indexOf("function usePaneFiles("), source.indexOf("export const Thread: FC<"));
  const drop = { current: null as null | ((files: File[]) => void) };
  const state = { activeThreadId: "A", threadScopedSettingsPending: false, setRagPanelHidden() {} };
  const added: string[] = [];
  const effects: Function[] = [];
  const store = Object.assign((select: Function) => select(state), { getState: () => state });
  const memo: unknown[] = [];
  let i = 0;
  const deps = {
    useChatRuntimeStore: store, useContext: () => drop, PaneDropContext: {}, useFileLoadKey: () => "single:B",
    useInDetachedChat: () => false, useChatSplitStore: { getState: () => ({ split: chat("B") }) },
    useAui: () => ({ composer: () => ({ addAttachment: (f: File) => added.push(f.name) }) }),
    useCallback: (fn: Function) => fn, useMemo: (fn: Function) => memo[i++] ??= fn(),
    useLayoutEffect: (fn: Function) => fn(), useEffect: (fn: Function) => effects.push(fn),
    paneFileTargets: new Map(), beginComposerFileLoad: () => () => {}, wasAttachmentAddCancelled: () => false,
  };
  const files = new Function(...Object.keys(deps), stripTypeScriptTypes(hook) + ";return usePaneFiles;")(...Object.values(deps));
  function render() {
    i = 0;
    files("B", "B", state.activeThreadId === "B");
    for (const effect of effects.splice(0)) effect();
  }
  render();
  drop.current!([new File(["data"], "B.zip")]);
  state.activeThreadId = "B";
  render();
  state.threadScopedSettingsPending = true;
  await new Promise<void>((done) => queueMicrotask(done));
  assert.deepEqual(added, []);
  state.threadScopedSettingsPending = false;
  render();
  await new Promise<void>((done) => queueMicrotask(done));
  assert.deepEqual(added, ["B.zip"]);
});

test("only the owning pane watches the project panel's pending attachment", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const body = thread.slice(thread.indexOf("function useFileLoadKey"), thread.indexOf("const PaneAttachment ="));
  const store = runtime("A");
  changeSplit(store, chat("B"));
  focusPane(store, true);
  let target = "project:P:nonce";
  const key = new Function(
    "useChatSplitStore", "useBrowserStore", "chatKeyOfThread",
    "useNativeAttachmentTargetKey", "useContext", "NewChatNonceContext",
    stripTypeScriptTypes(body) + ";return useFileLoadKey;",
  )((select: Function) => select(useChatSplitStore.getState()),
    (select: Function) => select({ chat: "single:B" }), (id: string) => "single:" + id,
    () => target, () => "new-1", null);
  assert.deepEqual([key("A"), key("B")], ["single:A", "single:B"]);
  assert.equal(key(null), "project:P:nonce");
  target = "single:implicit:nonce";
  assert.equal(key(null), "single:new-1");
});

test("an open split cannot claim a Compare or detached continuation", () => {
  const source = readSrc("components/assistant-ui/thread.tsx").split("const ContinueMessageBarForLastMessage:")[1];
  const start = source.indexOf("const runThreadId =");
  const guard = source.slice(start, source.indexOf("const pairing =", start));
  const check = source.slice(source.indexOf("const lostFocus =", start), source.indexOf("if (!stillThere", start));
  const evaluate = new Function(
    "useInComparePane", "useInDetachedChat", "useAuiState", "useChatSplitStore", "state",
    stripTypeScriptTypes(guard + check) + ";return [splitOpen, Boolean(lostFocus)]",
  );
  const split = { split: chat("B") };
  for (const [compare, side] of [[false, false], [true, false], [false, true]]) {
    const result = evaluate(() => compare, () => side, () => "C",
      Object.assign((select: Function) => select(split), { getState: () => split }),
      { activeThreadId: null });
    assert.deepEqual(result, [!compare && !side, !compare && !side]);
  }
});

test("a pane waiting for focus cannot send with the outgoing settings", () => {
  assert.match(readSrc("features/chat/chat-page.tsx"), /deferWhileThreadSettingsLoad\(apply, \{ allowDefaults: true \}\)/);
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /onResumeClick=\{settingsBlocked \? undefined : resumeQueue\}/);
  assert.match(thread, /<PromptQueueStack [^>]*blocked=\{settingsBlocked\}/);
  assert.match(thread, /!isDictating && !settingsBlocked \? pills : null/);
  assert.match(thread, /const showPermissions = !splitOpen \|\| \(chatActive && !pairing\)/);
  assert.match(thread, /const inactivePane = splitOpen && !chatActive/);
  assert.match(thread, /const settingsBlocked = inactivePane \|\| \(splitOpen && threadScopedSettingsPending\)/);
  const submit = thread.slice(thread.indexOf("const handleSubmit = useCallback("));
  const guard = submit.split("}) => {")[1].split("cancelReplyRef.current =")[0];
  const reject = new Function("takeAskUserLiteralReply", "focusSubmit",
    `const inactivePane = true, disabled = false, inputRef = {current: {}}, event = {preventDefault() {}};
     const document = {activeElement: inputRef.current}, submitIntentRef = {current: "default"};
     const composerIdentity = "B", composerText = "hello"; ${guard}`);
  let cancelled = 0;
  const pending = { current: null };
  reject(() => () => cancelled++, pending);
  assert.equal(cancelled, 1);
  assert.equal(pending.current, null);
  reject(() => null, pending);
  assert.deepEqual(pending.current, { id: "B", text: "hello", intent: "default" });
  assert.match(thread, /inactivePane && !parkedRun\.has\(referenceThreadId\)/);
});

test("split project picks and research panels stay with the visible thread", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /const projectId = useChatProjectScope\(\);[\s\S]*usePlusProjectFiles\(search, projectId\)[\s\S]*pickProjectFile\(projectId, fileLoadKey, path,/);
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /openRun\.threadId !== splitThreadId/);
  assert.equal(page.match(/<SingleContent [^>]*splitThreadId=\{splitThreadId\}/g)?.length, 2);
  assert.match(page, /s\.sessions\[s\.openRunId\]\?\.run\.threadId === splitThreadId[\s\S]*?<ResearchActivitySheet\s+runId=\{splitResearchRun\}/);
});

test("annotations wait for their original pane before reporting a send", async () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const code = page.slice(page.indexOf("function sendDocumentAnnotations("), page.indexOf("function useStoredChatSummary("));
  for (const change of ["adding", "scheduled", "none"]) {
    let sent = 0;
    const pane = { querySelectorAll: () => [{ offsetParent: {}, isConnected: true, closest: () => null, requestSubmit: () => sent++ }] };
    let focused: object = pane;
    const composer = {
      getState: () => ({ text: "", attachments: [] }),
      addAttachment: async () => { if (change === "adding") focused = {}; },
    };
    const submit = new Function("browserComposerScope", "withProjectPlace", "createAnnotationsFile", "requestAnimationFrame",
      stripTypeScriptTypes(code) + ";return sendDocumentAnnotations;")(
      () => focused, () => ({}), () => ({}), (next: () => void) => {
        if (change === "scheduled") focused = {};
        next();
      },
    );
    assert.equal(await submit({ composer: () => composer }, {}), change === "none");
    assert.equal(sent, Number(change === "none"));
  }
});

test("a tool answer cannot submit the other thread's visible form", () => {
  const source = readSrc("components/assistant-ui/tool-ui-ask-user.tsx");
  const fn = source.slice(source.indexOf("function visibleComposerForm"), source.indexOf("const AskUserToolUIImpl"));
  const form = () => ({ offsetParent: {}, closest: () => null });
  const main = form();
  const split = form();
  const lookup = new Function("document", stripTypeScriptTypes(fn) + "; return visibleComposerForm;")({
    querySelectorAll: () => [main, split],
  });
  assert.equal(lookup({ closest: () => ({ querySelectorAll: () => [split] }) }), split);
  assert.equal(lookup({ closest: () => ({ querySelectorAll: () => [] }) }), undefined);
});
