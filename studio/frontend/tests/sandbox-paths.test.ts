// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { sandboxPathsFrom } from "../src/features/chat/utils/sandbox-paths.ts";

test("the card reads the paths an approved call may see in the sandbox", () => {
  assert.deepEqual(sandboxPathsFrom({ read: ["/srv/a.csv", 3, ""], write: ["/srv/out"] }), {
    read: ["/srv/a.csv"],
    write: ["/srv/out"],
  });
  assert.deepEqual(sandboxPathsFrom({ read: [] }), { read: [], write: [] });
  assert.equal(sandboxPathsFrom(undefined), undefined);
  assert.equal(sandboxPathsFrom({ read: "/srv" }), undefined);
});

test("the approval card shows the sandbox line from the tool_start field", () => {
  const adapter = readFileSync(new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url), "utf8");
  assert.match(adapter, /sandboxPathsFrom\(toolEvent\.sandbox_paths\)/);
  const card = readFileSync(
    new URL("../src/components/assistant-ui/tool-confirmation-controls.tsx", import.meta.url),
    "utf8",
  );
  assert.match(card, /data-slot="sandbox-paths"/);
  assert.match(card, /toolApproval\.sandboxed/);
});
