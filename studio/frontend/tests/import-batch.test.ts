// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ImportOptions } from "../src/features/chat/utils/chat-import.ts";
import type {
  ImportBatchItem,
  ImportBatchResult,
} from "../src/features/chat/utils/import-batch.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Outcome = { saved: number; error?: string };

function load(outcomes: Record<string, Outcome>) {
  return loadWithStubs<{
    importChatBatch: (
      items: ImportBatchItem[],
      projectId: null,
    ) => Promise<ImportBatchResult>;
  }>(new URL("../src/features/chat/utils/import-batch.ts", import.meta.url), {
    "./chat-import": {
      fileImportSource: () => ({}),
      importConversationsFromSource: async (
        source: { name: string },
        _projectId: unknown,
        options: ImportOptions,
      ) => {
        const { saved, error } = outcomes[source.name];
        options.onProgress?.({ imported: saved, failed: 0, bytesRead: 0 });
        if (error) throw new Error(error);
        return { imported: saved, failed: 0 };
      },
    },
    "./chat-import-names": { chatImportOrder: (x: unknown) => x },
  });
}

const item = (name: string): ImportBatchItem => ({
  name,
  open: async () => ({ name }) as never,
});

test("a file that stops partway keeps the chats it saved and is not called unreadable", async () => {
  const { importChatBatch } = load({
    "ok.json": { saved: 2 },
    "cut.json": { saved: 3, error: "Unexpected end of JSON." },
    "bad.json": { saved: 0, error: "Not JSON." },
  });
  const result = await importChatBatch(
    [item("ok.json"), item("cut.json"), item("bad.json")],
    null,
  );
  assert.equal(result.imported, 5);
  assert.deepEqual(result.partial, ["cut.json"]);
  assert.deepEqual(result.unreadable, ["bad.json"]);
});
