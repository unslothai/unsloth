// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { buildConversationHtmlBody } from "../src/features/chat/utils/conversation-html.ts";
import { renderConversationBlocks } from "../src/features/chat/utils/conversation-markdown.ts";
import {
  DEFAULT_PDF_EXPORT_PREFS,
  normalizePdfExportPrefs,
  pdfMessageKept,
  pdfMessagePreview,
  togglePickedRange,
  visiblePdfRows,
  withoutModelNames,
} from "../src/features/chat/utils/pdf-export-options.ts";

test("defaults keep today's PDF: logo, model name, no thinking, every message", () => {
  assert.deepEqual(DEFAULT_PDF_EXPORT_PREFS, {
    branding: true,
    modelName: true,
    thinking: false,
    scope: "all",
  });
});

test("saved prefs fall back field by field when storage holds junk", () => {
  assert.deepEqual(normalizePdfExportPrefs(undefined), DEFAULT_PDF_EXPORT_PREFS);
  assert.deepEqual(
    normalizePdfExportPrefs({ branding: false, modelName: "no", thinking: true, scope: "everything" }),
    { branding: false, modelName: true, thinking: true, scope: "all" },
  );
});

test("scope keeps questions, answers or the picked indexes", () => {
  const roles = ["system", "user", "assistant", "user", "assistant"];
  const kept = (options: Parameters<typeof pdfMessageKept>[2]) =>
    roles.flatMap((role, index) => (pdfMessageKept(role, index, options) ? [index] : []));
  assert.deepEqual(kept({ scope: "all" }), [0, 1, 2, 3, 4]);
  assert.deepEqual(kept({ scope: "questions" }), [1, 3]);
  assert.deepEqual(kept({ scope: "answers" }), [2, 4]);
  assert.deepEqual(kept({ scope: "custom", picked: [3, 4] }), [3, 4]);
  assert.deepEqual(kept({ scope: "custom" }), []);
});

test("shift-click picks or clears the whole range between two rows", () => {
  const order = [0, 2, 3, 5, 7];
  assert.deepEqual(togglePickedRange([], order, 3, null, true), [3]);
  assert.deepEqual(togglePickedRange([3], order, 7, 3, true), [3, 5, 7]);
  assert.deepEqual(togglePickedRange(order, order, 0, 5, false), [7]);
  // 4 is a thinking-only reply, hidden while Thinking is off.
  assert.deepEqual(togglePickedRange([0, 4, 7], order, 0, null, false), [4, 7]);
});

test("hiding the model drops the header model and every reply's name", () => {
  const conversation = withoutModelNames({
    title: "Chat",
    model: "NemoChonk-Nano-95B-A7B-Preview-GGUF",
    messages: [
      { role: "user", content: "test" },
      { role: "assistant", content: "ok", model: "gemma-4-E2B-it", quant: "UD-Q4_K_XL" },
    ],
  });
  assert.equal(conversation.model, undefined);
  const body = buildConversationHtmlBody([conversation]);
  assert.doesNotMatch(body, /gemma|UD-Q4|NemoChonk/);
  assert.match(body, /<h3 class="role">Assistant<\/h3>/);
});

test("PDF thinking stays out unless asked for", () => {
  const blocks = [
    { kind: "thinking", text: "Let me add them." },
    { kind: "text", text: "It is 4." },
  ] as const;
  assert.equal(renderConversationBlocks(blocks, "pdf"), "It is 4.");
  assert.match(
    renderConversationBlocks(blocks, "pdf", { thinking: true }),
    /<details>\n<summary>thinking<\/summary>\n\nLet me add them\.\n\n<\/details>\n\nIt is 4\./,
  );
});

test("previews flatten whitespace and cut long messages", () => {
  assert.equal(pdfMessagePreview("  a\n\n b  "), "a b");
  assert.equal(pdfMessagePreview("Use this:\n```python\nprint(1)\n```"), "Use this: print(1)");
  // Printed as typed, so an empty preview would hide the message from the picker.
  assert.equal(pdfMessagePreview("```hello```"), "```hello```");
  assert.equal(pdfMessagePreview("x".repeat(200), 10), `${"x".repeat(9)}…`);
});

test("a reply that is only thinking is listed only while thinking is included", () => {
  const rows = [
    { index: 0, role: "user", preview: "hi" },
    { index: 1, role: "assistant", preview: "pondering", thinkingOnly: true },
    { index: 2, role: "assistant", preview: "hello" },
  ];
  assert.deepEqual(visiblePdfRows(rows, false).map((row) => row.index), [0, 2]);
  assert.deepEqual(visiblePdfRows(rows, true).map((row) => row.index), [0, 1, 2]);
});

test("a second export request cancels the first and marks a new request for the open dialog", async () => {
  const { usePdfExportDialogStore } = await import("../src/features/chat/stores/pdf-export-dialog-store.ts");
  const store = usePdfExportDialogStore.getState();
  const first = store.request({ title: "A", rows: [{ index: 0, role: "user", preview: "a" }], hasThinking: false, hasModel: false });
  const id = usePdfExportDialogStore.getState().requestId;
  const second = store.request({ title: "B", rows: [{ index: 3, role: "user", preview: "b" }], hasThinking: false, hasModel: false });
  assert.equal(await first, null);
  assert.equal(usePdfExportDialogStore.getState().requestId, id + 1);
  assert.equal(usePdfExportDialogStore.getState().open, true);
  usePdfExportDialogStore.getState().resolve(null);
  assert.equal(await second, null);
  assert.equal(usePdfExportDialogStore.getState().open, false);
});
