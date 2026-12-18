// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { parseSeedConfig } = await import(
  "../src/features/recipe-studio/utils/import/parsers/seed-config-parser.ts"
);

test("an imported local seed shows a filename and retains its original path", () => {
  const paths = [
    "/datasets/customer feedback.csv",
    String.raw`C:\datasets\customer feedback.csv`,
    String.raw`\\fileserver\datasets\customer feedback.csv`,
  ];
  const posixFileName = String.raw`customer\feedback.csv`;
  const posix = parseSeedConfig(
    { source: { seed_type: "local", path: `/datasets/${posixFileName}` } },
    "posix",
  );
  assert.equal(posix?.local_file_name, posixFileName);

  for (const path of paths) {
    const source = { seed_type: "local", path };
    const seed = parseSeedConfig({ source }, "local");
    assert.equal(seed?.local_file_name, "customer feedback.csv");
    assert.equal(seed?.hf_path, path);
    const savedLabel = parseSeedConfig({ source }, "local", {
      local_file_name: "feedback.csv",
    });
    assert.equal(savedLabel?.local_file_name, "feedback.csv");
  }
});
