// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { type PasteNode, pasteAsMarkdown } from "../src/features/chat/utils/rich-paste.ts";
import { readSrc } from "./helpers/kit.ts";

const LINK_HTML = '<p>Read the <a href="https://example.com/guide">install guide</a> first.</p>';
const LINK_PLAIN = "Read the install guide first.";

function linkTree(): PasteNode {
  const text = (value: string): PasteNode => ({ nodeType: 3, nodeName: "#text", childNodes: [], textContent: value });
  const link: PasteNode = {
    nodeType: 1,
    nodeName: "A",
    childNodes: [text("install guide")],
    textContent: "install guide",
    getAttribute: (name) => (name === "href" ? "https://example.com/guide" : null),
  };
  const p: PasteNode = {
    nodeType: 1,
    nodeName: "P",
    childNodes: [text("Read the "), link, text(" first.")],
    textContent: LINK_PLAIN,
    getAttribute: () => null,
  };
  return { nodeType: 1, nodeName: "BODY", childNodes: [p], textContent: LINK_PLAIN, getAttribute: () => null };
}

function pasteInto(
  value: string,
  data: { html?: string; plain: string; files?: unknown[] },
  execCommandWorks: boolean,
) {
  const inserted: string[] = [];
  const texts: string[] = [];
  let prevented = false;
  const input = {
    value,
    selectionStart: value.length,
    selectionEnd: value.length,
    focus() {},
    setSelectionRange() {},
  } as unknown as HTMLTextAreaElement;
  const g = globalThis as Record<string, unknown>;
  const saved = { document: g.document, requestAnimationFrame: g.requestAnimationFrame };
  g.document = {
    execCommand: (_command: string, _ui: boolean, text: string) => {
      if (execCommandWorks) inserted.push(text);
      return execCommandWorks;
    },
  };
  g.requestAnimationFrame = (callback: () => void) => callback();
  try {
    pasteAsMarkdown(
      {
        clipboardData: {
          types: data.html ? ["text/html", "text/plain"] : ["text/plain"],
          getData: (type: string) => (type === "text/html" ? (data.html ?? "") : type === "text/plain" ? data.plain : ""),
          files: data.files ?? [],
        },
        currentTarget: input,
        preventDefault: () => {
          prevented = true;
        },
      },
      (next) => texts.push(next),
      () => linkTree(),
    );
  } finally {
    Object.assign(g, saved);
  }
  return { inserted, texts, prevented };
}

test("a copied link pastes into an edit box as a Markdown link", () => {
  const result = pasteInto("", { html: LINK_HTML, plain: LINK_PLAIN }, true);
  assert.equal(result.prevented, true);
  assert.deepEqual(result.inserted, ["Read the [install guide](https://example.com/guide) first."]);
});

test("without execCommand the Markdown is written at the caret", () => {
  const result = pasteInto("Note: ", { html: LINK_HTML, plain: LINK_PLAIN }, false);
  assert.equal(result.prevented, true);
  assert.deepEqual(result.texts, ["Note: Read the [install guide](https://example.com/guide) first."]);
});

test("plain text and file pastes are left to the browser and the attachment handler", () => {
  for (const data of [{ plain: LINK_PLAIN }, { html: LINK_HTML, plain: LINK_PLAIN, files: [{}] }]) {
    const result = pasteInto("", data, true);
    assert.equal(result.prevented, false);
    assert.deepEqual(result.inserted, []);
    assert.deepEqual(result.texts, []);
  }
});

const thread = readSrc("components/assistant-ui/thread.tsx");

function block(start: string): string {
  const [, rest] = thread.split(start, 2);
  assert.ok(rest !== undefined, `source no longer contains ${start}`);
  return (rest ?? "").split("\n};", 1)[0] ?? "";
}

test("the message and reply edit boxes paste rich text like the composer", () => {
  const hook = block("function useMarkdownPaste(");
  assert.match(hook, /isPlainPasteChord\(event\)/);
  assert.match(hook, /useChatPreferencesStore\.getState\(\)\.richTextPaste && !plainPaste/);
  assert.match(hook, /pasteAsMarkdown\(event, setText\)/);
  assert.match(
    block("const EditComposer: FC = () => {"),
    /<ComposerPrimitive\.Input\b[^]*?\{\.\.\.markdownPaste\}[^]*?\/>/,
  );
  assert.match(block("const AssistantMessage: FC = () => {"), /<textarea\b[^]*?\{\.\.\.markdownPaste\}/);
});
