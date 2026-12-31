// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

import {
  closeProjectSettings,
  openProjectSettings,
  useProjectSettingsDialogStore,
} from "../src/features/chat/stores/project-settings-dialog-store.ts";
import { withProjectServer } from "../src/features/chat/utils/project-servers.ts";

test("turning off file instructions before the first save returns queues a clear", () => {
  const src = readSrc("features/chat/components/project-settings-panel.tsx");
  const component = src.slice(src.indexOf("function InstructionsFile("), src.indexOf("export function ProjectSettingsPanel("));
  const { outputText } = ts.transpileModule(component, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.React, jsxFactory: "render" },
  });
  const changes: Array<string | null> = [];
  const state = [true, "rules.md", null];
  const render = (tag: string, props: { onClick?: () => void; onCheckedChange?: (next: boolean) => void }) => {
    if (tag === "Button") save = props.onClick!;
    if (tag === "Switch") toggle = props.onCheckedChange!;
  };
  let save!: () => void;
  let toggle!: (next: boolean) => void;
  const bindings = {
    render, React: { Fragment: "fragment" }, Button: "Button", Input: "Input", Switch: "Switch",
    useT: () => String, useState: () => [state.shift(), () => {}], useEffect: () => {}, cn: () => "",
  };
  const panel = new Function(...Object.keys(bindings), `${outputText}; return InstructionsFile;`)(...Object.values(bindings));
  panel({ project: { id: "p" }, onSave: (file: string | null) => changes.push(file) });
  save();
  toggle(false);
  assert.deepEqual(changes, ["rules.md", null]);
});

test("switching a server gives the project its own set, also with all of them on", () => {
  const on = ["a", "b"];
  assert.deepEqual(withProjectServer(null, on, "a", false), ["b"]);
  assert.deepEqual(withProjectServer(["b"], on, "b", false), []);
  assert.deepEqual(withProjectServer([], on, "a", true), ["a"]);
  assert.deepEqual(withProjectServer(["b"], on, "a", true), ["b", "a"]);
  assert.deepEqual(withProjectServer(["off", "b"], on, "b", false), ["off"]);
});

test("Edit can open on the folder, and closing forgets it", () => {
  const { getState } = useProjectSettingsDialogStore;
  openProjectSettings("p1", true);
  assert.deepEqual(getState(), { projectId: "p1", showFolder: true });
  closeProjectSettings();
  assert.deepEqual(getState(), { projectId: null, showFolder: false });
});
