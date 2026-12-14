// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type ExportApi = {
  startExportRun: (params: Record<string, unknown>) => Promise<unknown>;
};

test("the export run POST is never resent on a network error", async () => {
  const calls: { input: unknown; options: unknown }[] = [];
  const api = loadWithStubs<ExportApi>(
    new URL("../src/features/export/api/export-api.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (input: unknown, _init: unknown, options: unknown) => {
          calls.push({ input, options });
          return new Response(JSON.stringify({ id: "r1", phase: "success" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        },
      },
      "@/lib/format-fastapi-error": { readFastApiError: async () => "" },
      "@/lib/open-stream-response": { openStreamResponse: async () => null },
      "@/lib/sse-framing": { takeSseFrame: () => null },
    },
    { relativePassthrough: true },
  );
  await api.startExportRun({ op_id: "r1", load: { checkpoint_path: "/x" } });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].input, "/api/export/run");
  assert.deepEqual(calls[0].options, { retryNetworkErrors: false });
});
