// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { cachedModelInfo } = await import(
  "../src/features/hub/lib/hf-cache.ts"
);

test("a cold metadata lookup preserves GGUF parameters and caches the result", async () => {
  const name = "test/cold-gguf";
  const total = 8_190_735_360;
  let requests = 0;
  const fetchInfo: typeof fetch = async (input) => {
    requests += 1;
    const url = new URL(input instanceof Request ? input.url : String(input));
    const fields = url.searchParams.getAll("expand");
    return Response.json({
      _id: "cold-gguf",
      id: name,
      private: false,
      gated: false,
      lastModified: "2026-09-01T00:00:00Z",
      tags: ["gguf"],
      ...(fields.includes("gguf")
        ? { gguf: { total, architecture: "qwen3" } }
        : {}),
    });
  };

  const result = await cachedModelInfo({ name, fetch: fetchInfo });
  assert.equal(result.gguf?.total, total);
  const cached = await cachedModelInfo({ name, fetch: fetchInfo });
  assert.equal(cached.gguf?.total, total);
  assert.equal(requests, 1);
});

test("fifteen pinned models are looked up eight at a time, each once", async () => {
  let active = 0;
  let most = 0;
  const seen: string[] = [];
  const fetchInfo: typeof fetch = async (input) => {
    const id = String(input).split("/api/models/")[1].split(/\/revision|\?/)[0];
    seen.push(id);
    most = Math.max(most, ++active);
    await new Promise((resolve) => setTimeout(resolve, 2));
    active--;
    return Response.json({
      _id: id,
      id,
      lastModified: "2026-09-01T00:00:00Z",
    });
  };
  const names = Array.from({ length: 15 }, (_, i) => `test/pinned-${i}`);
  const rows = await Promise.all(
    names.map((name) => cachedModelInfo({ name, fetch: fetchInfo })),
  );
  assert.deepEqual(rows.map((row) => row.name), names);
  assert.deepEqual(seen, names);
  assert.equal(most, 8);
});
