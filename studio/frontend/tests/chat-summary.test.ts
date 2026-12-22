// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { linkDomain, threadSources } from "../src/features/chat/lib/chat-summary.ts";

test("sources are the user's attachments and cited pages, newest first, each once", () => {
  const source = (url: string) => ({ type: "source", sourceType: "url", url });
  const attachments = [
    { id: "a1", name: "shot.png", content: [{ type: "image", image: "data:x" }] },
    { id: "a2", name: "notes.pdf", content: [{ type: "text", text: "..." }] },
    { id: "a3", name: "", content: [] },
  ];
  const sources = threadSources([
    { id: "u1", role: "user", content: [], attachments },
    { id: "m1", role: "assistant", content: [source("https://a.test/"), source("https://a.test/")] },
    { id: "m2", role: "assistant", content: [source("https://b.test/")] },
  ]);
  assert.deepEqual(sources.map(({ id }) => id), ["link:https://b.test/", "link:https://a.test/", "attachment:a2", "attachment:a1"]);
  assert.deepEqual(sources.slice(2).map((entry) => entry.kind === "attachment" && entry.image), [null, "data:x"]);
  assert.equal(linkDomain("https://www.example.com/a"), "example.com");
});
