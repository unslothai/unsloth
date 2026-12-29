// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { handler } from "./helpers/page-code.ts";

const OLD = "turn it into a pencil drawing";
const TYPED = "make the sky purple";

type Words = Record<string, string>;
type Run = (...args: unknown[]) => unknown;

const now = {
  tool: "create",
  opens: "edit",
  words: {} as Words,
  suggesting: null as string | null,
  whileRead: () => {},
  undo: [] as (() => void)[],
};
const loaded = new Map<string, Run>();
const code = (name: string): Run => {
  const run = loaded.get(name) ?? handler<Run>("features/images/images-page.tsx", name, scope);
  loaded.set(name, run);
  return run;
};
const scope: Record<string, unknown> = {
  workflow: "create",
  usedPrompts: { current: { create: "a red fox", edit: OLD, reference: "", transform: "" } },
  get latestPrompts() {
    return { current: now.words };
  },
  get latestIdeas() {
    return { current: { written: now.suggesting === null ? null : { before: now.suggesting, writing: true } } };
  },
  get withTypedWords() {
    return code("withTypedWords");
  },
  get addSource() {
    return code("addSource");
  },
  useImageWorkflowStore: { getState: () => ({ workflow: now.tool }) },
  setWorkflow: (tool: string) => {
    now.tool = tool;
  },
  applyEditSource: () => {
    now.tool = now.opens;
  },
  setPrompts: (next: (words: Words) => Words) => {
    now.words = next(now.words);
  },
  toast: (_said: string, { action }: { action: { onClick: () => void } }) => now.undo.push(action.onClick),
  readFile: (_file: unknown, onRead: Run) => {
    now.whileRead();
    onRead("data:,x");
  },
};

function add({
  create = TYPED,
  edit = OLD,
  zone = null as string | null,
  opens = "edit",
  suggesting = null as string | null,
  whileRead = () => {},
} = {}) {
  const words: Words = { create, edit, reference: "", transform: "" };
  Object.assign(now, { tool: "create", opens, words, suggesting, whileRead, undo: [] });
  if (zone) code("dropPicture")(zone, { file: {} });
  else code("addPicture")({});
  return now.words[now.tool];
}

test("words typed before a picture is added are the instruction for it", () => {
  for (const how of [{}, { opens: "transform" }, { zone: "edit" }, { zone: "reference" }]) {
    assert.equal(add(how), TYPED, JSON.stringify(how));
    assert.equal(now.words.create, "");
    assert.equal(now.undo.length, 0, "an instruction that already ran is no loss");
  }
});

test("words typed while the picture is read come along", () => {
  const whileRead = () => {
    now.words.create = TYPED;
  };
  assert.equal(add({ create: "make the", whileRead }), TYPED);
});

test("a half-written suggestion is no instruction, the words it started from are", () => {
  assert.equal(add({ create: "A vast purple", suggesting: TYPED }), TYPED);
});

test("the prompt of a finished picture stays where it is", () => {
  for (const create of ["a red fox", "a red fox ", "  "]) {
    assert.equal(add({ create }), OLD);
    assert.equal(now.words.create, create);
  }
});

test("a tool opened by hand keeps its own prompt", () => {
  const whileRead = () => {
    now.tool = "edit";
    now.words.edit = "remove the lamp";
  };
  assert.equal(add({ whileRead }), "remove the lamp");
  assert.equal(now.words.create, TYPED);
});

test("an instruction that was not sent yet comes back with Undo", () => {
  assert.equal(add({ edit: "remove the lamp" }), TYPED);
  now.undo[0]?.();
  assert.deepEqual([now.words.create, now.words.edit], [TYPED, "remove the lamp"]);
});

test("Undo keeps a newer Create draft", () => {
  add({ edit: "remove the lamp" });
  now.words.create = "a moonlit forest";
  now.undo[0]();
  assert.deepEqual([now.words.create, now.words.edit], ["a moonlit forest", "remove the lamp"]);
});

test("Undo keeps edits made after the picture arrived", () => {
  add({ edit: "remove the lamp" });
  now.words.edit = "make the sky purple and add stars";
  now.undo[0]();
  assert.equal(now.words.edit, "make the sky purple and add stars");
});
