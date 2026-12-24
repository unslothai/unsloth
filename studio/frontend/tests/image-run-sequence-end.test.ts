// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { runInNewContext } from "node:vm";
import ts from "./helpers/typescript.mjs";
import { readSrc } from "./helpers/kit.ts";

test("a page that leaves between two runs says so once, a hidden or finished one does not", () => {
  const source = readSrc("features/images/api.ts");
  const start = source.indexOf("export function endSequenceWithPage(");
  const end = source.indexOf("\n}\n", start) + 3;
  assert.ok(start >= 0 && end > start);
  const code = ts.transpileModule(source.slice(start, end), {
    compilerOptions: { module: ts.ModuleKind.CommonJS },
  }).outputText;

  const sent: string[] = [];
  const window = new EventTarget();
  const context = {
    window,
    exports: {} as { endSequenceWithPage: (id: string) => (complete: boolean) => void },
    authFetch: async (url: string, init: RequestInit, options: { retryNetworkErrors: boolean }) => {
      assert.equal(url, "/api/inference/images/generate/end-sequence");
      assert.equal(init.keepalive, true);
      assert.equal(options.retryNetworkErrors, false);
      sent.push((init.headers as Record<string, string>)["X-Unsloth-Run-Sequence"]);
      throw new Error("the page is gone");
    },
  };
  runInNewContext(code, context);
  const watch = context.exports.endSequenceWithPage;
  const hide = (persisted: boolean) =>
    window.dispatchEvent(Object.assign(new Event("pagehide"), { persisted }));

  const finished = watch("finished");
  finished(true);
  const failed = watch("failed");
  failed(false);
  watch("closed");
  hide(true);
  assert.deepEqual(sent, ["failed"]);
  hide(false);
  assert.deepEqual(sent, ["failed", "closed"]);
});
