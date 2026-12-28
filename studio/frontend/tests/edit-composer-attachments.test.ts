// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const thread = readSrc("components/assistant-ui/thread.tsx");
const attachment = readSrc("components/assistant-ui/attachment.tsx");

function block(source: string, start: string): string {
  const [, rest] = source.split(start, 2);
  assert.ok(rest !== undefined, `source no longer contains ${start}`);
  const [body] = (rest ?? "").split("\n};", 1);
  return body ?? "";
}

const editComposer = block(thread, "const EditComposer: FC = () => {");

test("the edit composer shows the attachments it will resend", () => {
  assert.match(
    editComposer,
    /<ComposerAttachments\b[^>]*\/>[\s\S]{0,500}<ComposerPrimitive\.Input\b/,
  );
});

test("the edit box keeps the prompt's line at full width, with the standard button pair", () => {
  const user = block(thread, "const UserMessage: FC = () => {");
  assert.match(
    user,
    /aui-user-message-root [^"]*\bpt-6 pb-4 text-ui-15p5 \[font-weight:410\]/,
  );
  assert.match(
    editComposer,
    /aui-edit-composer-wrapper [^"]*\bpt-6 pb-4 text-ui-15p5 \[font-weight:410\]/,
  );
  assert.match(
    editComposer,
    /aui-edit-composer-root flex w-full flex-col rounded-xl/,
  );
  assert.match(
    editComposer,
    /minRows=\{2\}\s*className="aui-edit-composer-input [^"]*\bpx-5 py-3\.5/,
  );
  assert.match(editComposer, /aui-edit-composer-footer mx-4 mb-4/);
  assert.match(
    editComposer,
    /<Button type="button" variant="outline">\s*\{t\("common\.cancel"\)\}/,
  );
  assert.match(editComposer, /type="submit"\s*variant="dark"\s*disabled=/);
});

test("Send is disabled once the edit leaves nothing to send", () => {
  assert.match(
    editComposer,
    /const editEmpty = useAuiState\(\(\{ composer \}\) => composer\.isEmpty\);/,
  );
  assert.match(editComposer, /disabled=\{researchActive \|\| editEmpty\}/);
});

test("a paste opens like any attachment, and can go back in the box even once sent", () => {
  assert.match(attachment, /<AttachmentPreviewDialog redactFromReload=\{isComposer\}>\{chip\}</);
  assert.match(attachment, /pastedTextOf\(file\) \?\? pastedTextContentBody\(sentText \?\? ""\)/);
});

test("a deferred edit is cancelled by changed text, attachments or thread", () => {
  const changed = editComposer.slice(editComposer.indexOf("const editChanged ="), editComposer.indexOf("const running ="));
  const effect = editComposer.slice(editComposer.indexOf("if (!resend)"), editComposer.indexOf("}, [aui, itemId, remoteId"));
  const resume = new Function("itemId", "text", "files", "running", `
    const resend = { itemId: "A", text: "sent", files: ["1", "2"] };
    const useAuiState = read => read({ composer: { text, attachments: files.map(id => ({ id })) } });
    const ready = true, split = false;
    let result = "waiting";
    const setResend = () => result = "cancel";
    const aui = { composer: () => ({ send: () => result = "send" }) };
    ${changed}
    (() => { ${effect} })();
    return result;
  `);
  assert.equal(resume("A", "sent", ["1", "2"], true), "waiting");
  assert.equal(resume("A", "sent", ["1", "2"], false), "send");
  assert.equal(resume("B", "sent", ["1", "2"], false), "cancel");
  assert.equal(resume("A", "changed", ["1", "2"], true), "cancel");
  for (const files of [["1"], ["1", "3"], ["2", "1"], ["1", "2", "3"]]) {
    assert.equal(resume("A", "sent", files, false), "cancel");
  }
});
