// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { composerSource as text, composerCallbackJs, composerEffectJs, createCallback } from "./helpers/composer-callbacks.ts";
import { awaitsUserAnswer } from "../src/features/chat/utils/ask-user.ts";
import {
  composerKeyEventForImeSubmit,
  composerSubmitIntent,
  enterClosesImeSession,
  imeKeydownBlocksComposerSubmit,
  parkedSendSteer,
} from "../src/features/chat/utils/composer-preferences.ts";
import { isTemporaryDraft } from "../src/features/chat/utils/composer-draft.ts";
import { createPastedTextFile, draftPasteOf } from "../src/features/chat/utils/pasted-text.ts";
import { enText } from "./helpers/en-text.ts";
import { readSrc } from "./helpers/kit.ts";

const keyCallback = composerCallbackJs("onKeyDown");
const releaseCallback = composerEffectJs("const behavior = pendingFollowUpBehaviorRef.current;");
const failedImageSelector = composerCallbackJs("failedImageId");
const removeFailedImageCallback = composerEffectJs("if (!failedImageId) return;");
const reservedSendCallback = composerCallbackJs("sendReservedComposer");
const captureUnsentCallback = composerCallbackJs("captureUnsent");
const steerParkedSendCallback = composerCallbackJs("steerParkedSend");

test("the shipped main composer key handler protects IME and mention selection", () => {
  let submits = 0;
  let prevented = 0;
  const others: string[] = [];
  const composingRef = { current: false };
  const imeSessionOpenRef = { current: false };
  const skipEnterRef = { current: false };
  const deps = {
    composerSubmitIntent,
    composerKeyEventForImeSubmit,
    enterClosesImeSession,
    imeKeydownBlocksComposerSubmit,
    sendShortcut: "mod-enter",
    submitOnEnter: true,
    skipEnterRef,
    composingRef,
    imeSessionOpenRef,
    compositionEndedAtRef: { current: Number.NEGATIVE_INFINITY },
    justSentRef: undefined,
    refreshStuckTimer: () => undefined,
    setCompositionState: (value: boolean) => {
      composingRef.current = value;
    },
    onSubmitKey: () => {
      submits += 1;
    },
    onOtherKey: ({ key }: { key: string }) => others.push(key),
  };
  const onKey = createCallback(keyCallback, deps) as unknown as (
    event: Record<string, unknown>,
  ) => void;
  const event = {
    key: "Enter",
    metaKey: true,
    ctrlKey: false,
    shiftKey: false,
    altKey: false,
    keyCode: 13,
    nativeEvent: { isComposing: false },
    preventDefault: () => {
      prevented += 1;
    },
  };
  imeSessionOpenRef.current = true;
  onKey({ ...event, nativeEvent: { isComposing: true } });
  onKey(event); // Candidate-confirming Enter can arrive with native isComposing=false.
  assert.equal(submits, 0);
  composingRef.current = false;
  skipEnterRef.current = true;
  onKey(event);
  assert.equal(submits, 0);
  skipEnterRef.current = false;
  onKey({ ...event, metaKey: false });
  assert.equal(submits, 0);
  onKey(event);
  assert.equal(submits, 1);
  assert.ok(prevented > 0);
  others.length = 0;
  imeSessionOpenRef.current = true;
  onKey({ ...event, key: "ArrowUp", keyCode: 229, metaKey: false, nativeEvent: { isComposing: true } });
  assert.deepEqual(others, []);
  imeSessionOpenRef.current = false;
  composingRef.current = false;
  onKey({ ...event, key: "ArrowUp", keyCode: 38, metaKey: false });
  assert.deepEqual(others, ["ArrowUp"]);
});

test("idle IME Enter sends, the WebKit candidate-confirming Enter does not (#12137)", () => {
  let submits = 0;
  const others: string[] = [];
  const composingRef = { current: false };
  const imeSessionOpenRef = { current: false };
  const compositionEndedAtRef = { current: Number.NEGATIVE_INFINITY };
  const deps = {
    composerSubmitIntent,
    composerKeyEventForImeSubmit,
    enterClosesImeSession,
    imeKeydownBlocksComposerSubmit,
    sendShortcut: "enter",
    submitOnEnter: true,
    skipEnterRef: { current: false },
    composingRef,
    imeSessionOpenRef,
    compositionEndedAtRef,
    justSentRef: undefined,
    refreshStuckTimer: () => undefined,
    setCompositionState: (value: boolean) => {
      composingRef.current = value;
    },
    onSubmitKey: () => {
      submits += 1;
    },
    onOtherKey: ({ key }: { key: string }) => others.push(key),
  };
  const onKey = createCallback(keyCallback, deps) as unknown as (
    event: Record<string, unknown>,
  ) => void;
  const imeEnter = (timeStamp: number) => ({
    key: "Enter",
    metaKey: false,
    ctrlKey: false,
    shiftKey: false,
    altKey: false,
    keyCode: 229,
    timeStamp,
    nativeEvent: { isComposing: false },
    preventDefault: () => undefined,
  });
  imeSessionOpenRef.current = true;
  onKey({ ...imeEnter(1000), nativeEvent: { isComposing: true } });
  assert.equal(submits, 0);
  imeSessionOpenRef.current = false;
  composingRef.current = false;
  compositionEndedAtRef.current = 1995;
  onKey(imeEnter(2000));
  assert.equal(submits, 0);
  assert.equal(composingRef.current, true);
  onKey(imeEnter(2100));
  assert.equal(submits, 1);
  assert.equal(composingRef.current, false);
});

function parkedSendDeps(behavior: string) {
  return {
    awaitsUserAnswer,
    cancelReplyRef: { current: null },
    pendingSend: true,
    parkedRun: { has: () => false },
    referenceThreadId: "own-chat",
    inactivePane: false,
    hasPendingAttachments: false,
    pendingSendRef: { current: true },
    pendingFollowUpBehaviorRef: { current: behavior },
    indexingActive: false,
    threadScopedSettingsPending: false,
    threadIsRunning: false,
    promptQueueThreadIds: ["own-chat"],
    attachmentsAreQueueableText: false,
    hasMaterializingImageAttachments: false,
    hasMaterializingAudioAttachments: false,
    hasMaterializingVideoAttachments: false,
    preStreamThreadIds: ["own-chat"],
    stageSelectionQuotes: () => false,
    isResearchActive: false,
    usePromptQueueUI: { getState: () => ({}) },
    disableQueue: false,
    canQueueTextAttachmentsPrompt: false,
    overlay: false,
    hasPendingAudio: false,
    setPendingSend: () => undefined,
  };
}

for (const active of ["runtime", "pre-stream", "queue", "idle", "answer"]) {
  test(`parked send retains the submitted follow-up choice with ${active} state at release`, () => {
    const calls: unknown[] = [];
    const deps = {
      ...parkedSendDeps("steer"),
      aui: {
        composer: () => ({
          getState: () => ({ text: "Follow up", attachments: [] }),
        }),
        thread: () => ({
          getState: () => ({
            isRunning: active === "runtime",
            messages: active === "answer" ? [{
              role: "assistant",
              content: [{ type: "tool-call", toolName: "ask_user", result: "Asked the user: Which format?" }],
            }] : [],
          }),
        }),
      },
      dismissWaitToast: () => undefined,
      hasPreStreamRunReservation: () => active === "pre-stream",
      isPromptQueueSending: () => active === "queue" || active === "answer",
      canQueueCurrentPrompt: true,
      queueComposerText: (wait: boolean, behavior: string) =>
        calls.push([wait, behavior]),
      hasAttachments: false,
      clearStoredDraft: () => calls.push("clear"),
      sendReservedComposer: () => calls.push("send"),
    };
    createCallback(releaseCallback, { ...deps, inactivePane: true })();
    assert.equal(deps.pendingSendRef.current, true);
    assert.deepEqual(calls, []);
    createCallback(releaseCallback, { ...deps, stageSelectionQuotes: () => true })();
    assert.equal(deps.pendingSendRef.current, true);
    assert.equal(deps.pendingFollowUpBehaviorRef.current, "steer");
    const release = createCallback(releaseCallback, deps);
    release();
    release(); // stale renders cannot release a consumed or cancelled send twice.
    assert.deepEqual(
      calls,
      active === "idle" || active === "answer"
        ? ["clear", "send"]
        : [[active !== "queue", "steer"]],
    );
    assert.equal(deps.pendingSendRef.current, false);
  });
}

test("a background file follow-up waits for idle before using its own settings", () => {
  const calls: string[] = [];
  let running = true;
  const deps = {
    ...parkedSendDeps("queue"),
    inactivePane: true,
    hasAttachments: true,
    attachmentsAreQueueableText: true,
    canQueueTextAttachmentsPrompt: true,
    canQueueCurrentPrompt: false,
    parkedRun: { has: () => true, bind: () => calls.push("bind") },
    aui: {
      thread: () => ({ getState: () => ({ isRunning: running, messages: [] }) }),
      composer: () => ({ getState: () => ({ text: "read this", attachments: [{}] }) }),
    },
    hasPreStreamRunReservation: () => false,
    hasPendingQueueStart: () => false,
    isPromptQueueSending: () => false,
    steerParkedSend: () => {},
    dismissWaitToast: () => {},
    clearStoredDraft: () => {},
    queueTextAttachmentsPrompt: () => assert.fail("inactive pane cannot capture queue defaults"),
    sendReservedComposer: () => calls.push("send"),
  };
  const release = createCallback(releaseCallback, deps);
  release();
  assert.equal(deps.pendingSendRef.current, true);
  running = false;
  release();
  release();
  assert.deepEqual(calls, ["bind", "send"]);
});

for (const [active, behavior] of [
  "runtime",
  "pre-stream",
  "queue",
  "ending",
].flatMap((a) => [
  [a, "queue"],
  [a, "steer"],
])) {
  test(`a ${behavior} attachment stays parked through ${active} state and sends once (#9210)`, () => {
    const calls: string[] = [];
    const state = { active: true };
    const deps = {
      ...parkedSendDeps(behavior),
      aui: {
        composer: () => ({
          getState: () => ({ text: "", attachments: [{ id: "image-1" }] }),
        }),
        thread: () => ({
          getState: () => ({
            messages: [],
            isRunning:
              state.active && (active === "runtime" || active === "ending"),
          }),
          cancelRun: () => calls.push("cancel-run") && (state.active = false),
        }),
      },
      dismissWaitToast: () => calls.push("dismiss"),
      hasPreStreamRunReservation: () => state.active && active === "pre-stream",
      isPromptQueueSending: () => state.active && active === "queue",
      hasPendingQueueStart: () => false,
      canQueueCurrentPrompt: false,
      queueComposerText: () => calls.push("queue-text"),
      queueTextAttachmentsPrompt: () => calls.push("queue-paste"),
      hasAttachments: true,
      clearStoredDraft: () => calls.push("clear"),
      sendReservedComposer: () => calls.push("send"),
      toast: { error: () => calls.push("error") },
    };
    const { pendingSendRef, pendingFollowUpBehaviorRef } = deps;
    const steerParkedSend = createCallback(steerParkedSendCallback, {
      ...deps,
      parkedSendSteer,
      referenceThreadId: "chat",
      stopRecoveredRun: () => false,
      cancelPreStreamRunForThreadIds: () => calls.push("cancel-pre-stream"),
    });
    const reading = createCallback(releaseCallback, {
      ...deps,
      hasPendingAttachments: true,
      steerParkedSend,
    });
    reading(); // A camera photo is still being read as the response runs.
    if (active === "ending") {
      state.active = false;
      reading(); // The response ends before the photo is ready.
    }
    assert.deepEqual(calls, []);
    assert.equal(pendingSendRef.current, true);
    assert.equal(pendingFollowUpBehaviorRef.current, behavior);

    const release = createCallback(releaseCallback, {
      ...deps,
      steerParkedSend,
    });
    if (state.active) release();
    const cancels =
      behavior === "queue" || active === "queue" || active === "ending"
        ? []
        : active === "runtime"
          ? ["cancel-pre-stream", "cancel-run"]
          : ["cancel-pre-stream"];
    assert.deepEqual(calls, cancels);
    assert.equal(pendingSendRef.current, true);
    state.active = false;
    release();
    release();
    assert.deepEqual(calls, [...cancels, "dismiss", "clear", "send"]);
  });
}

for (const hold of ["parked", "dictation"]) {
  test(`a failed camera read cancels the ${hold} send and keeps the rest of the draft`, () => {
    const error = { type: "incomplete", reason: "error" };
    const draft = {
      text: "Describe this photo",
      attachments: [
        { id: "doc", type: "document", status: error },
        { id: "ready", type: "image", status: { type: "requires-action" } },
        { id: "camera", type: "image", status: error },
      ],
    };
    const failedId = createCallback(
      failedImageSelector,
      {},
    ) as unknown as (state: { composer: typeof draft }) => string | undefined;
    const pendingSendRef = { current: hold === "parked" };
    const sendAfterDictationRef = { current: hold === "dictation" };
    const composer = {
      getState: () => draft,
      attachment: ({ id }: { id: string }) => ({
        remove: () => {
          assert.equal(
            pendingSendRef.current || sendAfterDictationRef.current,
            false,
          );
          draft.attachments = draft.attachments.filter((a) => a.id !== id);
        },
      }),
    };
    const removeFailed = createCallback(removeFailedImageCallback, {
      aui: { composer: () => composer },
      pendingSendRef,
      sendAfterDictationRef,
      failedImageId: failedId({ composer: draft }),
      cancelQueuedSend: () => {
        pendingSendRef.current = false;
        sendAfterDictationRef.current = false;
      },
    });
    removeFailed();
    assert.equal(pendingSendRef.current, false);
    assert.equal(draft.text, "Describe this photo");
    assert.deepEqual(
      draft.attachments.map((a) => a.id),
      ["doc", "ready"],
    );
    assert.equal(failedId({ composer: draft }), undefined);
  });
}

test("main cancels an audio upload only after a normal send reservation succeeds", () => {
  const run = (reservationToken: symbol | null) => {
    const calls: string[] = [];
    const deps = {
      aui: {
        threads: () => ({ __internal_getAssistantRuntime: () => undefined }),
        composer: () => ({
          getState: () => ({ text: "Draft", attachments: [] }),
          send: () => calls.push("send"),
        }),
      },
      reservePreStreamRun: () => reservationToken,
      formRef: { current: null },
      submittedChoice: { current: null },
      preStreamThreadIds: ["chat"],
      parkedRun: { bound: () => null },
      parseExternalModelId: () => null,
      useChatRuntimeStore: {
        getState: () => ({
          params: { checkpoint: "local/model" },
          incognito: false,
          draftMemoryOff: [],
          activeGgufVariant: null,
        }),
      },
      preStreamRunReservationRef: { current: null },
      toast: { error: () => calls.push("refused") },
      translate: enText,
      cancelAudioUpload: () => calls.push("cancel-upload"),
      claimThreadCreation: () => calls.push("claim"),
      projectScope: null,
      armJustSent: () => calls.push("arm"),
      releasePreStreamRunReservation: () => true,
      notifyPromptQueueRunFailed: () => undefined,
      referenceThreadId: "chat",
      captureUnsent: () => undefined,
    };
    const send = createCallback(reservedSendCallback, deps);
    send();
    return calls;
  };

  assert.deepEqual(run(null), ["refused"]);
  assert.deepEqual(run(Symbol("reservation")), [
    "cancel-upload",
    "claim",
    "send",
    "arm",
  ]);
});

test("a message whose file fails while sending comes back, above what was typed since", () => {
  const file = new File(["x"], "report.pdf");
  type Place = { scope: string; id?: string };
  const run = (openChat: string, typedSince: string, sentFrom: Place = { scope: "draft:chat" }, now = sentFrom, files = [file], memoryOff = false) => {
    let failed = () => {};
    let draft: { text: string; attachments: object[] } = { text: "Sent", attachments: files.map((file) => ({ file })) };
    const added: File[] = [];
    const stored: unknown[][] = [];
    const nothing = () => undefined;
    const draftScopeRef = { current: sentFrom.scope };
    const draftThreadIdRef = { current: sentFrom.id ?? "chat" };
    const aui = {
      threads: () => ({}),
      composer: () => ({
        getState: () => draft,
        setText: (text: string) => (draft = { ...draft, text }),
        send: () => (draft = { text: "", attachments: [] }),
      }),
    };
    createCallback(reservedSendCallback, {
      aui,
      reservePreStreamRun: (_ids: string[], options: { failed: () => void }) => {
        failed = options.failed;
        return Symbol("reservation");
      },
      formRef: { current: null },
      submittedChoice: { current: null },
      preStreamThreadIds: ["chat"],
      parkedRun: { bound: () => null },
      parseExternalModelId: () => null,
      useChatRuntimeStore: { getState: () => ({ params: {}, draftMemoryOff: [] }) },
      preStreamRunReservationRef: { current: null },
      cancelAudioUpload: nothing,
      claimThreadCreation: nothing,
      projectScope: null,
      armJustSent: nothing,
      captureUnsent: createCallback(captureUnsentCallback, {
        aui,
        draftMemoryIsOff: () => memoryOff,
        returnDraftMemoryOff: (key: string) => stored.push([key, "Memory off"]),
        justSentRef: { current: {} },
        composerIdentity: "chat",
        stillOnScreen: (identity: string) => identity === openChat,
        draftKeyRef: { current: "draft" },
        pasteDraftKeyRef: { current: "pastes" },
        draftScopeRef,
        draftThreadIdRef,
        isTemporaryDraft,
        INCOGNITO_DRAFT_SCOPE: "temporary",
        restoreDraftFiles: (files: File[]) => added.push(...files),
        draftPasteOf,
        latestPasteDraft: () => ["Pasted since"],
        writePasteDraft: (...entry: unknown[]) => stored.push(entry),
        saveDraftFiles: (key: string, files: File[]) => stored.push([key, files]),
        latestDraft: () => typedSince,
        writeComposerDraft: (...entry: string[]) => stored.push(entry),
      }),
    })();
    draft = { ...draft, text: typedSince };
    draftScopeRef.current = now.scope;
    draftThreadIdRef.current = now.id ?? "chat";
    failed();
    return [draft.text, added, stored];
  };
  assert.deepEqual(run("chat", "More"), ["Sent\n\nMore", [file], []]);
  assert.deepEqual(run("other", "More"), ["More", [], [["draft", "Sent\n\nMore"], ["draft", [file]]]]);
  const [temporary, remembered, ordinary] = [{ scope: "temporary" }, { scope: "draft", id: "temporary-1" }, { scope: "draft", id: "__new__" }];
  const saved = [["draft", "Sent\n\nMore"], ["draft", [file]]];
  assert.deepEqual(run("other", "More", temporary), ["More", [], []]);
  for (const chat of [temporary, remembered]) assert.deepEqual(run("chat", "More", chat), ["Sent\n\nMore", [file], []]);
  assert.deepEqual(run("chat", "More", remembered, temporary), ["Sent\n\nMore", [file], []], "the same chat, once it has a thread");
  assert.deepEqual(run("chat", "More", temporary, ordinary), ["More", [], []]);
  assert.deepEqual(run("chat", "More", remembered, ordinary), ["More", [], saved], "under its own key, which is kept in memory");
  const paste = createPastedTextFile("A long pasted log");
  assert.deepEqual(run("chat", "More", remembered, ordinary, [file, paste])[2], [saved[0], ["pastes", ["A long pasted log", "Pasted since"]], saved[1]]);
  const hugePaste = createPastedTextFile("x".repeat(250_001));
  const mixed = [file, paste, hugePaste];
  assert.deepEqual(run("chat", "More", undefined, undefined, mixed), ["Sent\n\nMore", mixed, []]);
  assert.deepEqual(run("other", "More", undefined, undefined, mixed), [
    "More",
    [],
    [["draft", "Sent\n\nMore"], ["pastes", ["A long pasted log", "Pasted since"]], ["draft", [file, hugePaste]]],
  ]);
  assert.deepEqual(run("other", "More", temporary, temporary, mixed), ["More", [], []]);
  assert.deepEqual(run("chat", "", ordinary, ordinary, [], true), ["Sent", [], [["draft", "Memory off"]]]);
  assert.deepEqual(run("other", "", ordinary, ordinary, [], true), ["", [], [["draft", "Memory off"], ["draft", "Sent"]]]);
  assert.deepEqual(run("chat", "", temporary, temporary, [], true)[2], []);
});

test("the composer's right controls keep their element across keystrokes", () => {
  const memo = text.slice(
    text.indexOf("const rightControls = useMemo("),
    text.indexOf("const documentsBar = useMemo("),
  );
  assert.match(memo, /<ComposerRightControls/);
  for (const prop of ["onSendClick", "onDictateClick", "onQueueClick"]) {
    assert.match(memo, new RegExp(`${prop}=\\{onRightControls\\w+\\}`));
  }
  assert.match(memo, /audioUploadBusy=\{audioUploadBusy\}/);
  assert.doesNotMatch(
    memo,
    /audioUpload=\{|=\{\(\) =>|=\{handleSubmit\}|=\{startDictation\}/,
  );
  assert.match(
    text,
    /rightControlHandlersRef\.current = \{ handleSubmit, startDictation \};/,
  );
  assert.match(text, /\{rightControls\}/);
});

test("main, edit and comparison composers use the setting and expose settings access", () => {
  assert.match(text, /submitMode="none"/);
  assert.match(
    text,
    /effectiveSendShortcut\(sendShortcut, editMultiline \? "\\n" : ""\) === "mod-enter"\s*\? "ctrlEnter"\s*: "enter"/,
  );
  assert.match(
    text,
    /const onRightControlsQueue = useCallback\(\s*\(\) => formRef\.current\?\.requestSubmit\(\),/,
  );
  assert.match(text, /onQueueClick=\{onRightControlsQueue\}/);
  assert.match(text, /<PlusMenuFooter \/>/);
  const compare = readSrc("features/chat/shared-composer.tsx");
  assert.match(
    compare,
    /composerSubmitIntent\(\s*imeKey \? composerKeyEventForImeSubmit\(e\) : e,\s*sendShortcut,\s*text,?\s*\)/,
  );
  assert.match(compare, /<PlusMenuFooter \/>/);
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(
    page,
    /showContextWindowUsage &&[\s\S]{0,100}view\.mode === "project" && activeThreadId != null/,
  );
});
