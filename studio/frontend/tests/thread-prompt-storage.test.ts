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

test("one saved prompt dialog spans both composers in Thread and ProjectLanding", () => {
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

  const page = readSrc("features/chat/chat-page.tsx");
  const landingStart = page.indexOf("function ProjectLanding({");
  const landingEnd = page.indexOf("\n}\n", landingStart);
  const landing = page.slice(landingStart, landingEnd);
  const runtimeHost = landing.indexOf("<RuntimeThreadPromptStorage>");
  const runtimeClose = landing.indexOf("</RuntimeThreadPromptStorage>");
  for (const child of ["<SingleContent threadId={pendingNewThreadId}", "<ProjectComposer"]) {
    assert.ok(
      runtimeHost >= 0 && runtimeHost < landing.indexOf(child) && landing.indexOf(child) < runtimeClose,
      child,
    );
  }
});

test("dialog mounts lazily, skips parent redraws, and survives composer and project swaps", () => {
  type Dialog = {
    open: boolean;
    onUse: (text: string) => void;
    onRunList: (items: string[]) => void;
  };
  let dialog: Dialog | undefined;
  let instance: object | undefined;
  let dialogRenders = 0;
  let activeRuntimeThreadId = "a";

  function PromptStorageDialog(props: Dialog) {
    dialog = props;
    instance = React.useRef(null);
    dialogRenders += 1;
    return null;
  }

  const {
    RuntimeThreadPromptStorage,
    ThreadPromptStorage,
    ThreadPromptStorageContext,
  } = loadWithStubs<
    typeof import("../src/components/assistant-ui/thread-prompt-storage.tsx")
  >(new URL("../src/components/assistant-ui/thread-prompt-storage.tsx", import.meta.url), {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@assistant-ui/react": {
      useAuiState: (selector: (s: { threadListItem: { id: string } }) => string) =>
        selector({ threadListItem: { id: activeRuntimeThreadId } }),
    },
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
  const render = (key: string, name: string, tick = 0) => React.act(() => {
    root.render(React.createElement(ThreadPromptStorage, {
      key,
      children: React.createElement(Composer, { key: name, name, "data-tick": tick } as { name: string }),
    }));
  });

  render("a", "welcome");
  assert.equal(dialogRenders, 0);
  React.act(() => setOpen(false));
  assert.equal(dialogRenders, 0);

  React.act(() => setOpen(true));
  assert.equal(dialogRenders, 1);
  const original = instance;
  dialog!.onUse(" draft");

  React.act(() => setOpen(false));
  assert.equal(dialogRenders, 2);

  render("a", "dock", 1);
  render("a", "dock", 2);
  assert.equal(dialogRenders, 2);

  React.act(() => setOpen(true));
  assert.equal(instance, original);
  assert.equal(dialog!.open, true);
  dialog!.onUse(" edited");
  dialog!.onRunList([" one", "two"]);
  assert.deepEqual(events, ["welcome draft", "dock edited", "dock one,two"]);

  const reopenAfterAbort = setOpen;
  render("b", "welcome");
  React.act(() => reopenAfterAbort(true));
  assert.equal(dialogRenders, 3);

  React.act(() => setOpen(true));
  assert.notEqual(instance, original);
  assert.equal(dialog!.open, true);

  // ProjectLanding wraps ProjectComposer -> SingleContent/Thread, which nests ThreadPromptStorage.
  activeRuntimeThreadId = "proj-1";
  const renderProject = (sent: boolean) => React.act(() => {
    root.render(
      React.createElement(
        RuntimeThreadPromptStorage,
        null,
        sent
          ? React.createElement(ThreadPromptStorage, null, React.createElement(Composer, { key: "dock", name: "proj-dock" }))
          : React.createElement(Composer, { key: "project", name: "proj" }),
      ),
    );
  });

  renderProject(false);
  const rendersBeforeProjectOpen = dialogRenders;
  React.act(() => setOpen(true));
  const projectInstance = instance;
  assert.equal(dialogRenders, rendersBeforeProjectOpen + 1);
  React.act(() => setOpen(false));

  renderProject(true);
  assert.equal(dialogRenders, rendersBeforeProjectOpen + 2);
  React.act(() => setOpen(true));
  assert.equal(instance, projectInstance);
  dialog!.onUse(" saved");
  assert.equal(events.at(-1), "proj-dock saved");

  activeRuntimeThreadId = "proj-2";
  renderProject(false);
  React.act(() => setOpen(true));
  assert.notEqual(instance, projectInstance);

  // hideComposer skips hosting a dialog.
  const rendersBeforeHidden = dialogRenders;
  let hiddenContext: unknown = "unset";
  function Reader() {
    hiddenContext = React.useContext(ThreadPromptStorageContext);
    return null;
  }
  React.act(() => {
    root.render(
      React.createElement(ThreadPromptStorage, {
        hideComposer: true,
        children: React.createElement(Reader),
      }),
    );
  });
  assert.equal(hiddenContext, null);
  assert.equal(dialogRenders, rendersBeforeHidden);

  React.act(() => root.unmount());
});
