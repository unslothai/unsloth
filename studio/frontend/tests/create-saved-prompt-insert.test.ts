// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Ideas from "../src/features/create/ideas.tsx";
import { open, react } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";

const chat = await import(
  "../src/features/chat/prompt-storage/insert-prompt.ts"
);
const list = await import("../src/features/create/saved-prompt-list.ts");

function composer(kind: "image" | "edit" | "video", value: string) {
  const box = {
    value,
    selectionStart: value.length,
    selectionEnd: value.length,
    isConnected: true,
    focus: () => undefined,
    setSelectionRange(start: number, end: number) {
      this.selectionStart = start;
      this.selectionEnd = end;
    },
  };
  Object.assign(globalThis, {
    document: { execCommand: () => false },
    requestAnimationFrame: (run: () => void) => run(),
  });
  const saved = {
    entries: [{ id: "1", kind: "image", name: "Light", text: "soft light" }],
    load: async () => undefined,
  };
  const { load } = createShell({
    react: { ...react, Suspense: "Suspense", lazy: () => "PromptManager" },
    "@/features/chat": chat,
    "./composer": { promptBox: () => box, ComposerPopover: "Popover" },
    "./prompt-parts": { takesParts: () => false },
    "./prompt-writer-api": { listPromptWriters: async () => [] },
    "./saved-prompt-list": list,
    "./saved-prompts": {
      useSavedPrompts: (select: (state: typeof saved) => unknown) =>
        select(saved),
    },
  });
  const { IdeasButton, usePromptIdeas } = load<typeof Ideas>("ideas.tsx");
  let ideas: ReturnType<typeof usePromptIdeas>;
  const page = open(() => {
    ideas = usePromptIdeas({
      kind,
      active: true,
      generating: false,
      prompt: box.value,
      setPrompt: (next) => {
        box.value = next;
      },
    });
    return { type: IdeasButton, props: { ideas } };
  });
  const pick = async (manager = false) => {
    await page.settle();
    ideas.setView("saved");
    await page.settle();
    if (manager) {
      await page.click("Edit saved prompts");
      page.find("PromptManager")[0].props.onUse("ink");
    } else {
      page.find("button", { title: "soft light" })[0].props.onClick();
    }
    await page.settle();
  };
  return { box, pick, ideas: () => ideas, settle: page.settle };
}

test("saved image prompts stack from the list and manager, and Undo removes the last one", async () => {
  const { box, pick, ideas } = composer("image", "a fox");
  await pick();
  assert.equal(box.value, "a fox\n\nsoft light");
  await pick(true);
  assert.equal(box.value, "a fox\n\nsoft light\n\nink");
  ideas().undo();
  assert.equal(box.value, "a fox\n\nsoft light");
});

test("in Edit a saved prompt replaces only the selection", async () => {
  const { box, pick, ideas } = composer("edit", "sky\nred\nsea");
  box.setSelectionRange(4, 7);
  await pick();
  assert.equal(box.value, "sky\n\nsoft light\n\nsea");
  assert.equal(box.selectionStart, "sky\n\nsoft light\n".length);
  ideas().undo();
  assert.equal(box.value, "sky\nred\nsea");
});

test("native insertion offers Undo until the browser restores the draft", async () => {
  const { box, pick, ideas, settle } = composer("image", "snow");
  document.execCommand = (_command, _showUI, text) => {
    box.value += text;
    return true;
  };
  await pick();
  assert.equal(box.value, "snow\n\nsoft light");
  assert.equal(ideas().written?.before, "snow");
  box.value = "snow";
  await settle();
  assert.equal(ideas().written, null);
});

test("a saved video prompt still replaces the draft", async () => {
  const { box, pick } = composer("video", "a fox");
  await pick();
  assert.equal(box.value, "soft light");
});
