// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { jsxRuntime, open, type Props, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const names = new Proxy({}, { get: (_target, name) => name });
const TREE: Record<string, string[]> = {
  "/home/me/code": ["blog", "shop-app", "todo-app"],
  "C:\\code": ["blog", "todo-app"],
  "/models": [],
};
const FILES: Record<string, { name: string; size_bytes: number }[]> = {
  "/models": [{ name: "train.jsonl", size_bytes: 9 }, { name: "eval.csv", size_bytes: 3 }],
};
const { FolderBrowser } = loadWithStubs<{ FolderBrowser: (props: Props) => unknown }>(
  new URL("../src/features/model-picker/components/model-selector/folder-browser.tsx", import.meta.url),
  {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@hugeicons/core-free-icons": names,
    "@hugeicons/react": names,
    "@/components/ui/button": names,
    "@/components/ui/checkbox": names,
    "@/components/ui/dialog": names,
    "@/components/ui/spinner": names,
    "@/features/chat": {
      browseFolders: async (path: string) => {
        const current = path.replace(/\/$/, "");
        return { current, parent: null, entries: TREE[current].map((name) => ({ name })), files: FILES[current] ?? [], suggestions: [], model_files_here: current === "/models" ? 5 : 2 };
      },
    },
    "@/features/hub/lib/format": { formatBytes: (bytes: number) => `${bytes} B` },
    "@/hooks/use-scroll-fades": { useScrollFades: () => ({}) },
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/chevron-icons": names,
    "@/lib/folder-icons": names,
    "@/lib/utils": { cn: () => "" },
  },
  { relativePassthrough: true },
);

let picked: string[];
beforeEach(() => {
  picked = [];
  Object.assign(globalThis, { document: { getElementById: () => null }, window: { setTimeout, clearTimeout } });
});

async function typed(text: string, initialPath = "/home/me/code") {
  const view = open(FolderBrowser, () => ({ open: true, onOpenChange: () => {}, onSelect: (path: string) => void picked.push(path), initialPath }));
  await view.settle();
  view.find("input", { role: "combobox" })[0].props.onChange({ target: { value: text } });
  await view.settle();
  if (text.includes("/")) {
    await new Promise((done) => setTimeout(done, 200));
    await view.settle();
  }
  const button = view.find("Button", { variant: "dark" })[0].props;
  return { view, button, label: JSON.stringify(button.children) };
}

test("the button uses the folder a typed name leaves, and shows its name", async () => {
  for (const text of ["todo", "TODO-APP", "todo-app "]) {
    const { button, label } = await typed(text);
    assert.match(label, /"todo-app"/);
    await button.onClick();
    assert.deepEqual(picked.splice(0), ["/home/me/code/todo-app"], text);
  }
  const { button } = await typed("todo", "C:\\code");
  await button.onClick();
  assert.deepEqual(picked, ["C:\\code/todo-app"]);
});

test("Ctrl+Enter picks what the button would", async () => {
  const { view } = await typed("todo");
  view.find("input", { role: "combobox" })[0].props.onKeyDown({ key: "Enter", ctrlKey: true, preventDefault() {}, stopPropagation() {} });
  assert.deepEqual(picked, ["/home/me/code/todo-app"]);
});

test("a name that fits several folders or none picks nothing", async () => {
  for (const text of ["app", "zzz"]) {
    const { button } = await typed(text);
    assert.equal(button.disabled, true, text);
    await button.onClick();
  }
  assert.deepEqual(picked, []);
});

test("an empty box and a typed path pick as before", async () => {
  for (const [text, path] of [["", "/home/me/code"], ["  ", "/home/me/code"], ["/home/me/code/", "/home/me/code"], ["/home/me/code/Todo-App", "/home/me/code/todo-app"]]) {
    await (await typed(text)).button.onClick();
    assert.deepEqual(picked.splice(0), [path], text);
  }
  assert.equal((await typed("/home/me/code/todo")).button.disabled, true);
});

test("the model files line speaks only of the folder the button uses", async () => {
  const shown = async (text: string) => {
    const { view } = await typed(text);
    const page = JSON.stringify(view.find("div").map(({ props }) => props.children));
    return ["folderBrowser.modelFileOther", "folderBrowser.empty"].filter((key) => page.includes(key)).join();
  };
  assert.equal(await shown(""), "folderBrowser.modelFileOther");
  assert.equal(await shown("todo"), "");
  assert.equal(await shown("zzz"), "");
  assert.equal(await shown("/models/"), "folderBrowser.modelFileOther");
});

test("a file is picked with one click and used with the button or a second click", async () => {
  const { view } = await typed("", "/models");
  const row = (name: string) => view.find("button", { role: "option" }).find((option) => JSON.stringify(option.props.children).includes(name))!;
  row("train.jsonl").props.onClick();
  await view.settle();
  assert.deepEqual(picked, []);
  assert.equal(row("train.jsonl").props["aria-selected"], true);
  await view.find("Button", { variant: "dark" })[0].props.onClick();
  assert.deepEqual(picked.splice(0), ["/models/train.jsonl"]);

  const typedName = await typed("eval", "/models");
  await typedName.button.onClick();
  assert.deepEqual(picked.splice(0), ["/models/eval.csv"]);

  const again = await typed("", "/models");
  for (let click = 0; click < 2; click += 1) {
    again.view.find("button", { role: "option" })[0].props.onClick();
    await again.view.settle();
  }
  assert.deepEqual(picked, ["/models/train.jsonl"]);
});
