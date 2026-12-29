// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { createDocumentFailures } from "../src/features/rag/lib/document-failures.ts";

const row = (id: string, status: string) => ({ id, status, filename: `${id}.pdf` });

test("a document that had failed before the chat opened is not reported", () => {
  const failures = createDocumentFailures();
  assert.equal(failures.listed([row("old", "failed"), row("new", "running")]), undefined);
  assert.equal(failures.listed([row("old", "failed"), row("new", "running")]), undefined);
  assert.equal(failures.listed([row("old", "failed"), row("new", "failed")])?.id, "new");
});

test("a failure is reported once, whether the list or the page sees it first", () => {
  const failures = createDocumentFailures();
  failures.shown([row("doc", "running")]);
  assert.equal(failures.listed([row("doc", "failed")])?.id, "doc");
  assert.equal(failures.shown([row("doc", "failed")]), undefined);
});

test("a retried document that fails again is reported again", () => {
  const failures = createDocumentFailures();
  failures.shown([row("doc", "pending")]);
  assert.equal(failures.shown([row("doc", "failed")])?.id, "doc");
  assert.equal(failures.shown([row("doc", "running")]), undefined);
  assert.equal(failures.shown([row("doc", "failed")])?.id, "doc");
});

test("a finished or removed document is not a failure", () => {
  const failures = createDocumentFailures();
  failures.listed([row("a", "running"), row("b", "running")]);
  assert.equal(failures.listed([row("a", "completed")]), undefined);
});
