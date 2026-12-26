// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Drives the shipped keydown handlers of every message box through whole IME sequences.
import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import * as prefs from "../src/features/chat/utils/composer-preferences.ts";
import { readSrc } from "./helpers/kit.ts";

function lift(file: string, isHandler: (node: ts.Node, text: string) => boolean): string {
  const source = ts.createSourceFile(file, readSrc(file), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const found: string[] = [];
  const visit = (node: ts.Node) => {
    const text = node.getText(source);
    if (isHandler(node, text)) found.push(text);
    ts.forEachChild(node, visit);
  };
  visit(source);
  assert.equal(found.length, 1);
  return ts.transpileModule(`return (${found[0]});`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText;
}
const HANDLERS = {
  chat: lift(
    "components/assistant-ui/thread.tsx",
    (n, text) =>
      ts.isArrowFunction(n) &&
      text.startsWith("(e: KeyboardEvent<HTMLTextAreaElement>) =>") &&
      text.includes("composerSubmitIntent"),
  ),
  compare: lift(
    "features/chat/shared-composer.tsx",
    (n, text) => ts.isFunctionDeclaration(n) && n.name?.text === "onKeyDown" && text.includes("composerSubmitIntent"),
  ),
  queued: lift(
    "components/assistant-ui/prompt-queue-list.tsx",
    (n, text) => ts.isArrowFunction(n) && text.startsWith("(event) =>") && text.includes("composerSubmitIntent"),
  ),
};

const SUBMIT_EDIT = lift(
  "components/assistant-ui/thread.tsx",
  (n, text) => ts.isArrowFunction(n) && /^\(\) => \{\s*if \(isComposingRef\.current\) return;/.test(text),
);
const COMPOSERS = ["chat", "compare", "edit", "queued"] as const;
type Composer = (typeof COMPOSERS)[number];
function mount(composer: Composer, sendShortcut = "enter") {
  const composingRef = { current: false };
  const imeSessionOpenRef = { current: false };
  const compositionEndedAtRef = { current: Number.NEGATIVE_INFINITY };
  const ime = prefs.newInputImeState();
  const queuedIme = prefs.inputImeHandlers(ime);
  let sent = 0;
  let now = 1000;
  const send = () => { sent += 1; };
  const deps: Record<string, unknown> = {
    ...prefs,
    sendShortcut, composingRef, imeSessionOpenRef, compositionEndedAtRef,
    submitOnEnter: composer !== "edit", skipEnterRef: { current: false }, justSentRef: undefined,
    refreshStuckTimer: () => undefined, refreshStuckImeTimer: () => undefined,
    setCompositionState: (value: boolean) => { composingRef.current = value; },
    onSubmitKey: send, onOtherKey: () => undefined,
    ime, saveEditing: send, finishEditing: () => assert.fail("edit cancelled"),
    text: "nihao", busy: false, isDictating: false, send,
  };
  const handler = HANDLERS[composer === "edit" ? "chat" : composer];
  const onKeyDown = new Function(...Object.keys(deps), handler)(...Object.values(deps));
  const submitEdit = new Function("aui", "isComposingRef", "resendAfterCancelRef", "clawSubmit", SUBMIT_EDIT)(
    { thread: () => ({ getState: () => ({ isRunning: false }) }), composer: () => ({ send }) },
    composingRef,
    { current: false },
    null,
  );
  // The edit box leaves Enter to assistant-ui's ComposerPrimitive.Input, which submits the form.
  const editInput = (event: { key: string; shiftKey: boolean; metaKey: boolean; ctrlKey: boolean }) => {
    if (event.key !== "Enter" || event.shiftKey) return;
    if (sendShortcut === "enter" || event.metaKey || event.ctrlKey) submitEdit();
  };
  return {
    sent: () => sent,
    wait: (ms: number) => { now += ms; },
    start: () => { queuedIme.onCompositionStart(); imeSessionOpenRef.current = true; composingRef.current = true; },
    end: () => {
      queuedIme.onCompositionEnd({ timeStamp: now });
      imeSessionOpenRef.current = false;
      composingRef.current = false;
      compositionEndedAtRef.current = now;
    },
    key: (key: string, init: Record<string, unknown> = {}) => {
      now += 5;
      const { isComposing = false, ...rest } = init;
      let prevented = false;
      const event = {
        key, keyCode: 13, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false, repeat: false,
        timeStamp: now, nativeEvent: { isComposing }, preventDefault: () => { prevented = true; }, stopPropagation: () => undefined,
        currentTarget: { value: "nihao" }, ...rest,
      };
      onKeyDown(event);
      if (composer === "edit" && !prevented && !isComposing) editInput(event);
    },
  };
}
const IME = { keyCode: 229 };

for (const composer of COMPOSERS) {
  test(`${composer}: Enter sends after a WebKit commit whose keydown follows compositionend (#25364)`, () => {
    const c = mount(composer);
    c.key("n", IME); c.start();
    c.key("i", { ...IME, isComposing: true });
    c.end(); c.key(" ", IME); // WebKit: compositionend, then the Space that picked the candidate.
    c.key("Enter"); // 5 ms later.
    assert.equal(c.sent(), 1);
  });

  test(`${composer}: the WebKit Enter that commits does not send, the next one does`, () => {
    for (const next of [{}, IME]) {
      const c = mount(composer);
      c.key("n", IME); c.start();
      c.end(); c.key("Enter", IME);
      c.key("Enter", { ...next, repeat: true }); // Still the same press.
      assert.equal(c.sent(), 0);
      c.wait(200);
      c.key("Enter", next);
      assert.equal(c.sent(), 1);
    }
  });

  test(`${composer}: fast typing, every word confirmed with Enter, sends only on the extra Enter`, () => {
    for (const order of ["webkit", "chromium"]) {
      for (const next of [{}, IME]) {
        const c = mount(composer);
        for (let word = 0; word < 5; word += 1) {
          c.key("n", IME); c.start();
          c.key("i", { ...IME, isComposing: true });
          if (order === "webkit") {
            c.end(); c.key("Enter", IME);
          } else {
            c.key("Enter", { ...IME, isComposing: true }); c.end();
          }
          assert.equal(c.sent(), 0, `${order} word ${word}`);
        }
        if (order === "chromium") c.wait(500); // Sooner, a 229 Enter still counts as the confirming one.
        c.key("Enter", next);
        assert.equal(c.sent(), 1, `${order} ${JSON.stringify(next)}`);
      }
    }
  });

  test(`${composer}: the Chromium Enter that commits does not send, the next one does`, () => {
    const c = mount(composer);
    c.key("n", IME); c.start();
    c.key("Enter", { ...IME, isComposing: true });
    c.end();
    assert.equal(c.sent(), 0);
    c.wait(200);
    c.key("Enter");
    assert.equal(c.sent(), 1);
  });

  test(`${composer}: a lost compositionend costs one Enter, not every Enter`, () => {
    for (const init of [{}, IME]) {
      const c = mount(composer);
      c.key("n", IME); c.start();
      c.key(" ", { ...IME, isComposing: true });
      c.wait(3000);
      c.key("Enter", init);
      assert.equal(c.sent(), 0);
      c.key("Enter", init);
      assert.equal(c.sent(), 1);
    }
  });

  test(`${composer}: plain keys follow the send shortcut setting, before and after a commit`, () => {
    for (const committed of [false, true]) {
      for (const [shortcut, init, sends] of [
        ["enter", {}, 1],
        ["enter", { shiftKey: true }, 0],
        ["enter", { metaKey: true }, 1],
        ["mod-enter", {}, 0],
        ["mod-enter", { metaKey: true }, 1],
      ] as const) {
        const c = mount(composer, shortcut);
        if (committed) {
          c.key("n", IME); c.start(); c.end(); c.key(" ", IME); c.wait(300);
        }
        c.key("Enter", init);
        assert.equal(c.sent(), sends, `${shortcut} ${JSON.stringify(init)} committed=${committed}`);
      }
    }
  });
}
