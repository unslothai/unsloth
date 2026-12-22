// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { linkDomain, threadSources } from "../src/features/chat/lib/chat-summary.ts";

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
