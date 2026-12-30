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

// SmallNode has no event dispatch. Give React's delegated submit listener
// the form as its native target, as both Enter and the Search button do.
function submitContainer() {
  const node = createContainer();
  let dispatch: (event: Event) => void;
  Object.assign(node, {
    addEventListener(
      type: string,
      listener: typeof dispatch,
      capture: boolean,
    ) {
      if (type === "submit" && !capture) {
        dispatch = listener;
      }
    },
  });
  return {
    node: node as unknown as Element,
    submit(form: Node) {
      const event = new Event("submit", { bubbles: true, cancelable: true });
      Object.defineProperty(event, "target", { value: form });
      dispatch(event);
      return event.defaultPrevented;
    },
  };
}

test("trying a knowledge base search in a portal does not submit the chat composer", async () => {
  const searches: string[] = [];
  let change: (event: { target: { value: string } }) => void;
  const { TrySearch } = loadWithStubs<{
    TrySearch: React.FC<{ kbId: string }>;
  }>(
    new URL("../src/features/rag/components/try-search.tsx", import.meta.url),
    {
      react: React,
      "react/jsx-runtime": jsxRuntime,
      "@/components/assistant-ui/citation-refs": {
        supportingSentence: () => null,
      },
      "@/components/ui/badge": { Badge: "span" },
      "@/components/ui/button": { Button: "button" },
      "@/components/ui/input": {
        Input: ({ onChange }: { onChange: typeof change }) => {
          change = onChange;
          return null;
        },
      },
      "@/components/ui/spinner": { Spinner: () => null },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: () => undefined,
      },
      "@/lib/error-message": { errorMessage: String },
      "@/lib/utils": { cn: () => "" },
      "../api/rag-api": {
        trySearch: (_scope: unknown, query: string) => {
          searches.push(query);
          return Promise.resolve({
            results: [{ chunkId: "1", text: "Meet at Elm Court." }],
          });
        },
      },
      "./rag-document-trigger": { RagDocumentTrigger: () => null },
    },
  );
  const composer = submitContainer();
  const dialog = submitContainer();
  const root = createRoot(composer.node);
  let sends = 0;
  const onSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    sends++;
  };
  try {
    await act(async () => {
      root.render(
        h(
          "form",
          { onSubmit },
          createPortal(h(TrySearch, { kbId: "notes" }), dialog.node),
        ),
      );
    });
    await act(async () => change({ target: { value: "Where do we meet?" } }));
    const searchForm = dialog.node.firstChild?.firstChild;
    assert.ok(searchForm);
    await act(async () => assert.ok(dialog.submit(searchForm)));
    assert.deepEqual(searches, ["Where do we meet?"]);
    assert.ok(dialog.node.textContent?.includes("Meet at Elm Court"));
    assert.equal(sends, 0);
    const composerForm = composer.node.firstChild;
    assert.ok(composerForm);
    await act(async () => assert.ok(composer.submit(composerForm)));
    assert.equal(sends, 1);
  } finally {
    await act(async () => root.unmount());
  }
});
