// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  normalizeQuoteText,
  quoteChipLabel,
} from "../src/features/chat/quotes/quote-prompt.ts";
import { useSelectionQuotes } from "../src/features/chat/quotes/selection-quotes-store.ts";
import {
  annotationsContentText,
  parseAnnotationsContent,
} from "../src/features/chat/utils/document-annotations.ts";
import { readSrc } from "./helpers/kit.ts";

test("reply annotations go out in annotate mode's format, marked as from this chat", () => {
  const annotations = {
    file: "Release notes",
    chat: true,
    items: [
      {
        quote: "Remote access + Monitor",
        request: "Does it work on Windows?",
      },
      // Add to chat may leave a passage without a comment.
      { quote: "New quantized models", request: "" },
    ],
  };
  const text = annotationsContentText(annotations);
  assert.ok(
    text.startsWith(
      '<document_annotations file="Release notes" chat="true">\n',
    ),
  );
  assert.match(text, /earlier replies in this chat/);
  assert.deepEqual(parseAnnotationsContent(text), annotations);
  // Files and pages keep their own header and wording.
  const page = annotationsContentText({
    file: "Docs",
    url: "https://x.test",
    items: [],
  });
  assert.equal(parseAnnotationsContent(page)?.chat, undefined);
  assert.doesNotMatch(page, /chat="true"/);
});

test("chip labels are one line and cut with an ellipsis", () => {
  assert.equal(
    quoteChipLabel("First model\n+ second model", 80),
    "First model + second model",
  );
  const label = quoteChipLabel("x".repeat(100), 20);
  assert.equal(label.length, 20);
  assert.ok(label.endsWith("…"));
  assert.equal(normalizeQuoteText("a \t\nb"), "a\nb");
});

test("quotes are kept per chat and cleared together", () => {
  const store = useSelectionQuotes.getState();
  const a = store.add("thread-a", "alpha", null);
  store.add("thread-a", "beta", null);
  store.add("thread-b", "gamma", null);
  store.setComment("thread-a", a, "  note  ");
  store.openEditor({ threadKey: "thread-a", id: a });

  let state = useSelectionQuotes.getState();
  assert.deepEqual(
    state.byThread["thread-a"]?.map((q) => [q.text, q.comment]),
    [
      ["alpha", "note"],
      ["beta", ""],
    ],
  );
  assert.equal(state.byThread["thread-b"]?.length, 1);

  store.remove("thread-a", a);
  state = useSelectionQuotes.getState();
  assert.equal(
    state.editing,
    null,
    "removing the quote being edited closes its card",
  );
  assert.deepEqual(
    state.byThread["thread-a"]?.map((q) => q.text),
    ["beta"],
  );

  store.clear("thread-a");
  state = useSelectionQuotes.getState();
  assert.equal(state.byThread["thread-a"], undefined);
  assert.equal(
    state.byThread["thread-b"]?.length,
    1,
    "another chat keeps its quotes",
  );
  store.clear("thread-b");
});

test("the composer stages quotes as an annotations attachment before any queue or send path", () => {
  const source = readSrc("components/assistant-ui/thread.tsx");
  const stage = source.indexOf(
    "if (!overlay && stageSelectionQuotes(intent)) {",
  );
  assert.ok(stage > 0);
  assert.ok(stage < source.indexOf("const liveThreadIsRunning =", stage));
  // After the gates that park or refuse a send, so a refused send keeps its chips.
  assert.ok(
    stage >
      source.indexOf(
        "if (disabled || shouldBlockSend()) {",
        source.indexOf("const handleSubmit = useCallback("),
      ),
  );
  assert.match(source, /createAnnotationsFile\(\{[\s\S]{0,120}chat: true,/);
  assert.match(source, /hasPendingAudio \|\|\s+hasQuotes;/);
  assert.match(source, /<SelectionQuoteLayer\s+threadKey=\{runtimeThreadId\}/);
  assert.match(
    source,
    /<ComposerQuoteChips threadKey=\{composerIdentity\} \/>/,
  );
});

test("replies are annotated with annotate mode's own mark and comment form", () => {
  const layer = readSrc("components/assistant-ui/selection-quote-layer.tsx");
  assert.match(layer, /from "@\/features\/browser\/annotate-parts"/);
  assert.match(layer, /<Mark\b/);
  assert.match(layer, /<CommentForm\b/);
  const browser = readSrc("features/browser/annotate-layer.tsx");
  assert.match(browser, /from "\.\/annotate-parts"/);
  assert.doesNotMatch(browser, /function (Mark|CommentForm)\(/);
});

test("the selection offer only reads replies, never inputs or editors", () => {
  const source = readSrc("components/assistant-ui/selection-quote-layer.tsx");
  // One action: a separate Quote also produced a blockquote and was redundant.
  assert.doesNotMatch(source, /chatComposer\.quotes\.quote"/);
  assert.match(source, /REPLY_SELECTOR = "\.aui-assistant-message-content"/);
  assert.match(source, /textarea, input, select, button, \[contenteditable\]/);
});
