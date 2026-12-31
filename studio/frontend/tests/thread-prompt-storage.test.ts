// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createContainer } from "./helpers/small-dom.ts";
import * as React from "react";
import * as jsxRuntime from "react/jsx-runtime";
import { createRoot } from "react-dom/client";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("one saved prompt dialog spans both composers under the runtime thread key", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const start = thread.indexOf("<GeneratedImageOverlayProvider key={runtimeThreadId}");
  const end = thread.indexOf("</GeneratedImageOverlayProvider>", start);
  const scope = thread.slice(start, end);
  assert.ok(start >= 0 && end > start);
  const host = scope.indexOf("<ThreadPromptStorage");
  const close = scope.indexOf("</ThreadPromptStorage>");
  for (const child of ["<ThreadWelcome", "<ThreadComposerDock"]) {
    assert.ok(host >= 0 && host < scope.indexOf(child) && scope.indexOf(child) < close, child);
  }
  assert.match(thread, /useContext\(ThreadPromptStorageContext\)/);
});

test("docking retains the dialog instance and forwards Use and Run to the live composer", () => {
  type Dialog = {
    open: boolean;
    onUse: (text: string) => void;
    onRunList: (items: string[]) => void;
  };
  let dialog!: Dialog;
  let instance!: object;
  function PromptStorageDialog(props: Dialog) {
    dialog = props;
    instance = React.useRef(null);
    return null;
  }
  const { ThreadPromptStorage, ThreadPromptStorageContext } = loadWithStubs<
    typeof import("../src/components/assistant-ui/thread-prompt-storage.tsx")
  >(new URL("../src/components/assistant-ui/thread-prompt-storage.tsx", import.meta.url), {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@/features/chat/prompt-storage/prompt-storage-dialog": { PromptStorageDialog },
  });

  const events: string[] = [];
  let setOpen!: (open: boolean) => void;
  function Composer({ name }: { name: string }) {
    const host = React.useContext(ThreadPromptStorageContext)!;
    setOpen = host.setOpen;
    React.useImperativeHandle(host.actions, () => ({
      onUse: (text: string) => events.push(name + text),
      onRunList: (items: string[]) => events.push(name + items.join(",")),
    }));
    return null;
  }

  const root = createRoot(createContainer() as unknown as Element);
  const render = (key: string, name: string) => React.act(() => {
    root.render(React.createElement(ThreadPromptStorage, {
      key,
      children: React.createElement(Composer, { key: name, name }),
    }));
  });
  render("a", "welcome");
  const original = instance;
  React.act(() => setOpen(true));
  dialog.onUse(" draft");
  React.act(() => setOpen(false));
  render("a", "dock");
  React.act(() => setOpen(true));
  assert.equal(instance, original);
  assert.equal(dialog.open, true);
  dialog.onUse(" edited");
  dialog.onRunList([" one", "two"]);
  assert.deepEqual(events, ["welcome draft", "dock edited", "dock one,two"]);

  const reopenAfterAbort = setOpen;
  render("b", "welcome");
  React.act(() => reopenAfterAbort(true));
  assert.notEqual(instance, original);
  assert.equal(dialog.open, false);
  React.act(() => root.unmount());
});
