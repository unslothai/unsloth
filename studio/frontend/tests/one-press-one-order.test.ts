// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { isImeKey, watchImeKeys } from "../src/lib/ime-key.ts";
import * as clicks from "../src/lib/second-click.ts";
import { stopButtonLabel } from "../src/features/images/lib/generation-stop.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

function keyHandler(file: string, marker: string, scope: Record<string, unknown>) {
  const tree = ts.createSourceFile("page.tsx", readSrc(file), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  let found = "";
  const visit = (node: ts.Node) => {
    const body =
      ts.isJsxAttribute(node) && node.initializer && ts.isJsxExpression(node.initializer)
        ? node.initializer.expression
        : ts.isVariableDeclaration(node)
          ? node.initializer
          : undefined;
    if (body && ts.isArrowFunction(body) && "name" in node && (node.name as ts.Node).getText(tree) === "onKeyDown") {
      const text = body.getText(tree);
      if (text.includes(marker)) found = text;
    }
    ts.forEachChild(node, visit);
  };
  visit(tree);
  assert.ok(found, `${file}: no key handler with ${marker}`);
  const js = ts.transpileModule(`return (${found});`, { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText;
  const all = { ...clicks, isImeKey, ...scope };
  return new Function(...Object.keys(all), js)(...Object.values(all)) as (event: unknown) => void;
}

function press(handler: (event: unknown) => void, given: Record<string, unknown> = {}) {
  let prevented = false;
  const { isComposing = false, ...rest } = given;
  handler({
    key: "Enter",
    repeat: false,
    shiftKey: false,
    ctrlKey: false,
    metaKey: false,
    isComposing,
    nativeEvent: { isComposing },
    currentTarget: { value: "a red kite", selectionStart: 10, selectionEnd: 10 },
    preventDefault: () => {
      prevented = true;
    },
    ...rest,
  });
  return prevented;
}

const boxes: [string, string, string, (order: () => void) => Record<string, unknown>][] = [
  ["Images", "features/images/images-page.tsx", "setSubmitAsk", (order) => ({
    recallPrompt: () => false, flushSync: (run: () => void) => run(), setPrompt: () => {}, setSubmitAsk: order,
  })],
  ["Video", "features/video/video-page.tsx", "setSubmitAsk", (order) => ({
    recallPrompt: () => false, flushSync: (run: () => void) => run(), setPrompt: () => {}, setSubmitAsk: order,
  })],
  ["the edit bar", "features/images/edit-bar/image-edit-bar.tsx", "describe()", (order) => ({ describe: order })],
  ["the mask from words", "features/images/mask-from-text-panel.tsx", "run()", (order) => ({ run: order })],
];
const page = new EventTarget();
watchImeKeys(page);
function happens(type: string, timeStamp: number, more: Record<string, unknown> = {}) {
  const event = new Event(type);
  for (const [name, value] of Object.entries({ isComposing: false, ...more, timeStamp })) Object.defineProperty(event, name, { value });
  page.dispatchEvent(event);
  return event as KeyboardEvent;
}

for (const [name, file, marker, scope] of boxes) {
  test(`${name}: the Return that confirms a Chinese or Japanese word is no order, the next one is`, () => {
    let orders = 0;
    const handler = keyHandler(file, marker, scope(() => (orders += 1)));
    const enter = (timeStamp: number, keyCode: number, isComposing = false) => {
      const nativeEvent = happens("keydown", timeStamp, { key: "Enter", keyCode, isComposing });
      return press(handler, { nativeEvent, keyCode });
    };
    // Safari: the word ends before its Return.
    happens("compositionstart", 10);
    happens("compositionend", 100);
    assert.equal(enter(102, 229), false);
    assert.equal(orders, 0);
    assert.equal(enter(180, 229), true, "a Return with an idle Pinyin keyboard is 229 as well");
    assert.equal(orders, 1);
    // Chrome and Firefox: the Return comes first.
    happens("compositionstart", 200);
    assert.equal(enter(300, 229, true), false);
    happens("compositionend", 302);
    assert.equal(orders, 1);
    assert.equal(enter(350, 13), true);
    assert.equal(orders, 2);
    // A word confirmed with the space bar or the mouse: nothing to swallow later.
    happens("compositionstart", 400);
    happens("compositionend", 500);
    happens("keydown", 501, { key: " ", keyCode: 229 });
    assert.equal(enter(600, 13), true);
    happens("compositionstart", 700);
    happens("focusout", 710);
    assert.equal(enter(720, 13), true);
    assert.equal(orders, 4);
  });
  test(`${name}: a held Enter counts once, a new press counts again`, () => {
    let orders = 0;
    const handler = keyHandler(file, marker, scope(() => (orders += 1)));
    assert.equal(press(handler), true);
    for (let i = 0; i < 40; i += 1) assert.equal(press(handler, { repeat: true }), true, "a repeat adds no line");
    assert.equal(orders, 1);
    press(handler);
    assert.equal(orders, 2);
    assert.equal(press(handler, { shiftKey: true }), false);
    assert.equal(press(handler, { isComposing: true }), false);
    assert.equal(press(handler, { key: "ArrowUp" }), false);
    assert.equal(orders, 2);
  });
}

const box = { contains: () => true };
const modified: [string, string, string, (order: () => void) => Record<string, unknown>][] = [
  ["Audio", "features/audio/audio-page.tsx", "generateShortcut", (order) => ({
    generateShortcut: { current: order }, pageRootRef: { current: box }, Node: Object,
  })],
  ["the podcast script", "features/audio/story/story-stage.tsx", "onRead", (order) => ({
    onRead: order, answerTo: () => null, document: {},
  })],
];
for (const [name, file, marker, scope] of modified) {
  test(`${name}: a held Ctrl + Enter counts once`, () => {
    let orders = 0;
    const handler = keyHandler(file, marker, scope(() => (orders += 1)));
    assert.equal(press(handler, { ctrlKey: true, target: box }), true);
    assert.equal(press(handler, { ctrlKey: true, target: box, repeat: true }), true);
    assert.equal(orders, 1);
    press(handler, { metaKey: true, target: box });
    assert.equal(orders, 2);
  });
}

test("How many for the next request does not renumber the running one", () => {
  const page = readSrc("features/images/images-page.tsx");
  const from = page.indexOf('setBusy("generating");', page.indexOf("localRun.current = true;"));
  const start = page.slice(from, page.indexOf("setGenStep(null);", from));
  const title = page.match(/ {2}const runTitle =[^;]+;/)?.[0];
  const stop = page.match(/\{(stopButtonLabel\([^\n]+\))\}/)?.[1];
  assert.ok(start && title && stop);
  const source = `
    let genTotal = 1;
    const setGenTotal = (n) => { genTotal = n; };
    const setBusy = () => {}, setGenDone = () => {};
    ${start}
    return (count, genDone, compareRun = null, stopping = false) => {
      ${title}
      return [runTitle, ${stop}];
    };`;
  const begin = new Function("runTotal", "stopButtonLabel", source);
  const show = begin(4, stopButtonLabel);
  assert.deepEqual(show(4, 0), ["Run 1/4", "Stop (0/4)"]);
  assert.deepEqual(show(2, 3), ["Run 4/4", "Stop (3/4)"]);
  assert.deepEqual(show(1, 1), ["Run 2/4", "Stop (1/4)"]);
  assert.deepEqual(show(2, 3, { title: () => "Cell D" }, true), ["Cell D", "Stopping…"]);
  assert.deepEqual(begin(1, stopButtonLabel)(4, 0), [undefined, "Stop"]);
});

// Key orders recorded with the input methods of macOS. K = keydown, U = keyup, S / E = the word starts / ends, * = composing.
const recorded: [string, string, number][] = [
  ["Safari, Pinyin, letters", "S E K229 U K13 U", 1],
  ["Safari, Japanese, one confirming Return", "S U E K229 U K13 U", 1],
  ["Safari, Japanese, two confirming Returns", "S K*229 U K*229 U E K229 K13 U", 1],
  ["Safari, Japanese, two confirming Returns, then a Return marked 229", "S K*229 U E K229 U K229 U", 1],
  ["Safari, Korean, last syllable open", "K13 U K13 U", 2],
];
for (const [name, order, orders] of recorded)
  test(`${name}: only a normal Return orders`, () => {
    let ran = 0;
    const [, file, marker, scope] = boxes[0];
    const handler = keyHandler(file, marker, scope(() => (ran += 1)));
    happens("focusin", 0);
    order.split(" ").forEach((step, at) => {
      const timeStamp = 1000 + at * 40;
      if (step === "S") happens("compositionstart", timeStamp);
      else if (step === "E") happens("compositionend", timeStamp);
      else if (step === "U") happens("keyup", timeStamp, { key: "Enter" });
      else {
        const keyCode = Number(step.replace(/\D/g, ""));
        press(handler, { keyCode, nativeEvent: happens("keydown", timeStamp, { key: "Enter", keyCode, isComposing: step[1] === "*" }) });
      }
    });
    assert.equal(ran, orders);
  });

test("Escape and the arrows stay with the field while an input method only stands by", () => {
  happens("focusin", 0);
  for (const key of ["Escape", "ArrowDown", "Backspace"])
    assert.equal(isImeKey(happens("keydown", 5000, { key, keyCode: 229 })), false, key);
  happens("compositionstart", 6000);
  happens("compositionend", 6100);
  assert.equal(isImeKey(happens("keydown", 6095, { key: "Escape", keyCode: 229 })), true, "the Escape that drops a word");
});

test("a name is not saved by the Return that confirms a word", () => {
  for (const [file, marker] of [
    ["components/media-title.tsx", "finish(null)"],
    ["features/images/edit-bar/image-edit-layer.tsx", "remove()"],
    ["features/generation-presets/media-generation-preset-control.tsx", "save()"],
    ["features/audio/transcript/speaker-name.tsx", "save()"],
  ]) {
    let saved = 0;
    const save = () => ((saved += 1), Promise.resolve());
    const handler = keyHandler(file, marker, {
      save, finish: save, remove: save, set: save, pin: { text: "" }, canSave: true,
    });
    const enter = (timeStamp: number) =>
      press(handler, { stopPropagation() {}, nativeEvent: happens("keydown", timeStamp, { key: "Enter", keyCode: 229 }) });
    happens("compositionstart", 10);
    happens("compositionend", 100);
    enter(102);
    assert.equal(saved, 0, file);
    enter(200);
    assert.equal(saved, 1, file);
  }
});
