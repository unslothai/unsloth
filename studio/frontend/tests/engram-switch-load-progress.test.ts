// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A reload that switches the Engram table downloads the table inside the load. The repo-wide
// reading measures the repo's default snapshot, never engram/<model>-engram-<P>.gguf_file, so it
// stayed at 0 bytes and the bar said "Loading cached model" for the whole multi-GB fetch.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  EMPTY_CACHE_MISS_WATCH,
  loadProgressReadsVariant,
  watchCacheMissDownload,
} from "../src/features/chat/lib/cache-miss-download.ts";

test("an Engram switch reads the quant's progress with the table, not the repo's", () => {
  assert.equal(
    loadProgressReadsVariant({ ggufVariant: "UD-Q4_K_XL", expectedBytes: 0, engramPrecision: "Q8_0" }),
    true,
  );
  assert.equal(loadProgressReadsVariant({ ggufVariant: "UD-Q4_K_XL", expectedBytes: 5 }), true);
  assert.equal(loadProgressReadsVariant({ ggufVariant: "UD-Q4_K_XL", expectedBytes: 0 }), false);
  assert.equal(loadProgressReadsVariant({ ggufVariant: null, engramPrecision: "Q8_0" }), false);
});

test("growth of the table partial on the variant reading starts the download bar", () => {
  // Readings the backend gives for UD-Q4_K_XL with the Q8_0 table (published sizes): quant cached,
  // table partial growing.
  const expected = 47_378_876_960;
  const first = watchCacheMissDownload(EMPTY_CACHE_MISS_WATCH, {
    downloaded_bytes: 25_359_120_000,
    expected_bytes: expected,
    progress: 0.535,
  });
  assert.equal(first.started, false);
  const next = watchCacheMissDownload(first.watch, {
    downloaded_bytes: 36_239_364_384,
    expected_bytes: expected,
    progress: 0.765,
  });
  assert.equal(next.started, true);
  assert.equal(next.percent, 77);
});

test("the load runtime watches and polls the variant reading for an Engram switch", () => {
  const runtime = readFileSync(
    new URL("../src/features/chat/hooks/use-chat-model-runtime.ts", import.meta.url),
    "utf8",
  );
  const watch = runtime.slice(runtime.indexOf("const cacheMissDownloadStarted = async"));
  const body = watch.slice(0, watch.indexOf("watchCacheMissDownload(cacheMissWatch, reading)"));
  assert.match(body, /getGgufDownloadProgress\([\s\S]*progressEngramPrecision/);
  // A change of source resets the baseline, so it is never read as growth.
  assert.match(body, /cacheMissWatch = EMPTY_CACHE_MISS_WATCH/);
  const poll = runtime.slice(runtime.indexOf("const pollDownload = async"));
  assert.match(poll.slice(0, 600), /ggufVariant && readsVariant\(\)/);
});
