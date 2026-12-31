// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

for (const temporary of [false, true]) {
  test(`Chat about this prepares the ${temporary ? "temporary" : "regular"} draft before navigation`, () => {
    const drafts = new Map<string, { text: string; temporary: boolean }>();
    const runtime = {
      setActiveThreadId: (id: string | null) => assert.equal(id, null),
      setActiveProjectId: (id: string | null) => assert.equal(id, null),
      setIncognito: (on: boolean) => assert.equal(on, temporary),
    };
    const { chatAboutTranscript } = loadWithStubs<
      typeof import("../src/features/audio/transcript/chat-about-transcript.ts")
    >(
      new URL("../src/features/audio/transcript/chat-about-transcript.ts", import.meta.url),
      {
        "@/features/chat": {
          newChatsStartTemporary: () => temporary,
          useChatRuntimeStore: { getState: () => runtime },
        },
        "@/features/chat/query-draft": {
          seedQueryDraft(text: string, ephemeral: boolean) {
            drafts.set("query-meeting", { text, temporary: ephemeral });
            return "query-meeting";
          },
        },
      },
    );
    let opened = false;
    chatAboutTranscript("Meeting", " First line.\nSecond line. ", ({ to, search }) => {
      assert.equal(to, "/chat");
      assert.deepEqual(drafts.get(search.new), {
        text: "Here is a transcript of “Meeting”:\n\nFirst line.\nSecond line.\n\n",
        temporary,
      });
      opened = true;
      return Promise.resolve();
    });
    assert.ok(opened);
  });
}
