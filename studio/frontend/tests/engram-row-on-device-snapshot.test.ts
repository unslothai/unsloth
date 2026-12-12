// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// An On Device quant pinned to a cache snapshot loads by that path, but its Engram tables are only
// listed by the repo id. Listing by the path answered no tables and hid the Engram Table row.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { modelConfigTarget } = await import(
  "../src/features/model-picker/model-config/model-config-handoff.ts"
);
const CONFIG_PAGE = readSrc("features/model-picker/components/model-config-page.tsx");

const REPO = "unsloth/Qwen4-35B-A3B-GGUF";
const SNAPSHOT =
  "/home/user/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/9527cf9bfdf025f46883dc06c7827e77499bd3cf";

test("an On Device quant pinned to a snapshot keeps its repo id beside the load path", () => {
  const target = modelConfigTarget(REPO, {
    source: "hub",
    isLora: false,
    loadId: SNAPSHOT,
    ggufVariant: "UD-IQ1_S",
    isDownloaded: true,
    isGguf: true,
  });
  assert.equal(target.id, SNAPSHOT);
  assert.equal(target.configId, REPO);
});

test("the Engram Table row lists tables by the repo id, not the load path", () => {
  const source = CONFIG_PAGE.match(/engramSource=\{[\s\S]*?\{\s*repoId:\s*([\w.?\s]+?),/);
  assert.ok(source, "engramSource is built in the config page");
  assert.equal(source[1], "configId");
  assert.match(CONFIG_PAGE, /const configId = target\.configId \?\? target\.id;/);
});
