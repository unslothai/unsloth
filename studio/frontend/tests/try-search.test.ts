// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { createPortal } from "react-dom";
import * as jsxRuntime from "react/jsx-runtime";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { createContainer } from "./helpers/small-dom.ts";

// Initialize small-dom before react-dom/client.
const { createRoot } = await import("react-dom/client");
const { act, createElement: h } = React;

const load = (path: string, stubs: Record<string, unknown>) =>
  loadWithStubs<Record<string, React.FC<Record<string, unknown>>>>(new URL(path, import.meta.url), {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    ...stubs,
  });
const { TrySearch } = load("../src/features/rag/components/try-search.tsx", {
  "@/components/assistant-ui/citation-refs": {},
  "@/components/ui/badge": {},
  "@/components/ui/button": { Button: "button" },
  "@/components/ui/input": { Input: () => null },
  "@/components/ui/spinner": {},
  "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore: () => undefined },
  "@/lib/error-message": {},
  "@/lib/utils": {},
  "../api/rag-api": {},
  "./rag-document-trigger": {},
});
const { PageBox } = load("../src/components/file-viewer/page-box.tsx", {
  "@/i18n": { useT: () => String },
});

// small-dom has no event dispatch, so hand React's own submit listener the form.
function submitContainer() {
  const node = createContainer();
  let listener: (event: Event) => void;
  node.addEventListener = (...[type, added, capture]: unknown[]) => {
    if (type === "submit" && !capture) listener = added as typeof listener;
  };
  return {
    node: node as unknown as Element,
    submit(form: unknown) {
      const event = new Event("submit", { bubbles: true, cancelable: true });
      Object.defineProperty(event, "target", { value: form });
      listener(event);
      return event.defaultPrevented;
    },
  };
}

for (const [name, element] of [
  ["Try a search", h(TrySearch, { kbId: "notes" })],
  ["the page box of a file it opens", h(PageBox, { page: 1, pages: 3, scroller: null, onGoTo() {} })],
] as const) {
  test(`submitting ${name} in a dialog does not submit the chat composer`, async () => {
    const composer = submitContainer();
    const dialog = submitContainer();
    const root = createRoot(composer.node);
    let sends = 0;
    const onSubmit = () => void sends++;
    await act(async () => root.render(h("form", { onSubmit }, createPortal(element, dialog.node))));
    const find = (node: ChildNode | null): ChildNode | null =>
      !node || node.nodeName === "form" ? node : find(node.firstChild);
    await act(async () => assert.ok(dialog.submit(find(dialog.node.firstChild))));
    assert.equal(sends, 0);
    await act(async () => void composer.submit(composer.node.firstChild));
    assert.equal(sends, 1);
    await act(async () => root.unmount());
  });
}
