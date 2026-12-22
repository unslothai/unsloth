// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ChatFile } from "../src/features/chat/lib/chat-files.ts";
import { linkDomain, summaryOutputs, threadSources } from "../src/features/chat/lib/chat-summary.ts";
import { readSrc } from "./helpers/kit.ts";

test("sources are the user's attachments and cited pages, newest first, each once", () => {
  const source = (url: string) => ({ type: "source", sourceType: "url", url });
  const image = "data:image/png;base64,AA";
  const sources = threadSources([
    {
      id: "u1",
      role: "user",
      content: [{ type: "text", text: "look" }],
      attachments: [
        { id: "a1", name: "shot.png", content: [{ type: "image", image }] },
        { id: "a2", name: "notes.pdf", content: [{ type: "text", text: "..." }] },
        { id: "a3", name: "", content: [] },
      ],
    },
    { id: "m1", role: "assistant", content: [source("https://www.example.com/a"), source("https://www.example.com/a")] },
    { id: "m2", role: "assistant", content: [source("https://docs.test/b")] },
  ]);
  assert.deepEqual(
    sources.map((entry) => [entry.id, entry.kind === "attachment" ? entry.image : undefined]),
    [["link:https://docs.test/b", undefined], ["link:https://www.example.com/a", undefined], ["attachment:a2", null], ["attachment:a1", image]],
  );
  assert.equal(linkDomain("https://www.example.com/a"), "example.com");
});

test("outputs leave the attachment copies to Sources and list files before snippets, newest first", () => {
  const file = (id: string, kind: ChatFile["kind"], messageId: string | null, name?: string): ChatFile => ({
    id,
    name: id,
    kind,
    messageId,
    prompt: null,
    ...(name ? { sandbox: { sessionId: "s", name } } : {}),
  });
  const outputs = summaryOutputs([
    file("old.png", "image", "m1"),
    file("snippet", "code", "m2"),
    file("new.html", "html", "m3"),
    file("upload", "file", null, ".unsloth_attachments/abc/shot.png"),
    file("loose.csv", "file", null, "loose.csv"),
  ]);
  assert.deepEqual(outputs.map((output) => output.id), ["new.html", "old.png", "loose.csv", "snippet"]);
});

test("only the shown chat publishes its summary, and one still answering drops the last chat's sources", () => {
  const summary = readSrc("features/chat/components/chat-summary.tsx");
  assert.match(summary, /const shown = useChatActive\(\);/);
  assert.match(summary, /sourcesOf\.current !== threadId\) \{\s*sourcesOf\.current = threadId;\s*useSummaryStore\.setState\(\{ sources: \[\] \}\);/);
});
