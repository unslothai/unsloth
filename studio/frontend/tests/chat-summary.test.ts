// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import type { ChatFile } from "../src/features/chat/lib/chat-files.ts";
import { linkDomain, summaryOutputs, threadSources } from "../src/features/chat/lib/chat-summary.ts";

const readSrc = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

test("sources are the user's attachments and cited pages, newest first, each once", () => {
  const messages = [
    {
      id: "u1",
      role: "user",
      content: [{ type: "text", text: "look" }],
      attachments: [
        { id: "a1", name: "shot.png", content: [{ type: "image", image: "data:image/png;base64,AA" }] },
        { id: "a2", name: "notes.pdf", content: [{ type: "text", text: "..." }] },
        { id: "a3", name: "", content: [] },
      ],
    },
    {
      id: "m1",
      role: "assistant",
      content: [
        { type: "text", text: "answer" },
        { type: "source", sourceType: "url", url: "https://www.example.com/a", title: "Example" },
        { type: "source", sourceType: "url", url: "https://www.example.com/a", title: "Again" },
      ],
    },
    {
      id: "m2",
      role: "assistant",
      content: [{ type: "source", sourceType: "url", url: "https://docs.test/b" }],
    },
  ];
  const sources = threadSources(messages);
  assert.deepEqual(
    sources.map((source) => source.id),
    ["link:https://docs.test/b", "link:https://www.example.com/a", "attachment:a2", "attachment:a1"],
  );
  const shot = sources.find((source) => source.id === "attachment:a1");
  assert.equal(shot?.kind === "attachment" && shot.image, "data:image/png;base64,AA");
  const notes = sources.find((source) => source.id === "attachment:a2");
  assert.equal(notes?.kind === "attachment" && notes.image, null);
  assert.equal(linkDomain("https://www.example.com/a"), "example.com");
});

const file = (id: string, kind: ChatFile["kind"], messageId: string | null, sandbox?: string): ChatFile => ({
  id,
  name: id,
  kind,
  messageId,
  prompt: null,
  ...(sandbox ? { sandbox: { sessionId: "s", name: sandbox } } : {}),
});

test("outputs leave the attachment copies to Sources and list files before snippets, newest first", () => {
  const outputs = summaryOutputs([
    file("old.png", "image", "m1"),
    file("snippet", "code", "m2"),
    file("new.html", "html", "m3"),
    file("upload", "file", null, ".unsloth_attachments/abc/shot.png"),
    file("loose.csv", "file", null, "loose.csv"),
  ]);
  assert.deepEqual(
    outputs.map((output) => output.id),
    ["new.html", "old.png", "loose.csv", "snippet"],
  );
});

test("Summary is its own header menu in Files' place, hidden on a new chat, with the Files list one step in", () => {
  const menu = readSrc("features/chat/components/chat-files-menu.tsx");
  assert.match(menu, /const shown = files\.length > 0 \|\| hasMessages;/);
  assert.match(menu, /icon=\{LeftToRightListBulletIcon\}/);
  assert.match(menu, /onViewAll=\{\(\) => setPage\("files"\)\}/);
  assert.match(menu, /onBack=\{\(\) => setPage\("summary"\)\}/);
  // The Files shortcut still opens straight to the list.
  assert.match(menu, /changeOpen\(!open, "files"\)/);
  const summary = readSrc("features/chat/components/chat-summary.tsx");
  // Hidden compare panes keep their runtime mounted; only the shown chat may publish.
  assert.match(summary, /const shown = useChatActive\(\);/);
  // Studio's own icons: Model hub, the browser's pages, the composer's Tools.
  assert.match(summary, /summaryGlyph\(DashboardCircleIcon\)/);
  assert.match(summary, /summaryGlyph\(WrenchIcon\)/);
  assert.doesNotMatch(summary, /chatFiles\.summary\.(context|instructions)|activePreset/);
  assert.match(summary, /label=\{t\("chatFiles\.summary\.tools"\)\}/);
  assert.match(readSrc("features/chat/workspace-surfaces.tsx"), /<SummaryBridge \/>/);
  // Studio's menu surface around the sidebar's own nav rows and hover-revealed section +.
  assert.match(menu, /"unsloth-plus-menu w-\[calc\(340px\*var\(--ui-space-scale,1\)\)\]/);
  assert.match(summary, /"sidebar-nav-btn flex h-\[calc\(30px\*var\(--ui-space-scale,1\)\)\]/);
  assert.match(summary, /className="sidebar-header-action"/);
  // Claude's Memory row, driving the same switch as the composer + menu's Memory.
  assert.match(summary, /label=\{t\("chatFiles\.summary\.memory"\)\}/);
  // ChatGPT's + per section: create (the composer + menu), attach files or connect apps.
  assert.match(summary, /triggerShortcut\("openComposerMenu"\)/);
  assert.match(summary, /triggerShortcut\("attachFiles"\)/);
  assert.match(summary, /useMcpServersDialogStore\.getState\(\)\.setOpen\(true\)/);
  // Run settings is back to one view.
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  assert.doesNotMatch(sheet, /role="tablist"|RunSummary/);
});
