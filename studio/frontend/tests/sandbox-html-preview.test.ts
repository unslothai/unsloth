// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  AUTO_OPEN_MAX_BYTES,
  EXTERNAL_PAGE_MAX_BYTES,
  MAX_HTML_PREVIEW_CARDS,
  type SandboxHtmlAutoOpenFacts,
  isPreviewableHtml,
  previewableHtmlFiles,
  sandboxHtmlAutoOpen,
  sandboxHtmlLabels,
  sandboxHtmlOpenKey,
  sandboxOpenFailure,
} from "../src/components/assistant-ui/sandbox-html-preview.ts";

const read = (path: string) =>
  readFileSync(fileURLToPath(new URL(path, import.meta.url)), "utf8");

test("only a tool-written .html or .htm file is previewable", () => {
  for (const name of ["page.html", "INDEX.HTM", "site/index.html", "a b/My Page.Html"]) {
    assert.equal(isPreviewableHtml(name), true, name);
  }
  for (const name of ["app.py", "page.html.txt", "html", ".html", "site/.html", "page.xhtml", "icon.svg", "notes.htmlx"]) {
    assert.equal(isPreviewableHtml(name), false, name);
  }
});

test("a result's HTML files keep their order and appear once", () => {
  const files = [
    { name: "data.csv", size: 10 },
    { name: "b.html", size: 2 },
    { name: "a.html", size: null },
    { name: "b.html", size: 3 },
  ];
  assert.deepEqual(previewableHtmlFiles(files), [
    { name: "b.html", size: 2 },
    { name: "a.html", size: null },
  ]);
  assert.deepEqual(previewableHtmlFiles([{ name: "plot.png", size: 1 }]), []);
  assert.ok(MAX_HTML_PREVIEW_CARDS >= 1);
});

test("a page opens under the file chip's key, titled by its name and folder", () => {
  assert.equal(sandboxHtmlOpenKey("thread1", "site/index.html"), "sandbox:thread1:site/index.html");
  assert.deepEqual(sandboxHtmlLabels("page.html"), { title: "page.html", folder: null });
  assert.deepEqual(sandboxHtmlLabels("site/docs/index.html"), { title: "index.html", folder: "site/docs" });
});

const live: SandboxHtmlAutoOpenFacts = {
  messageCreatedAtMs: 10_000,
  appSessionStartedAtMs: 5_000,
  htmlFileCount: 1,
  fileSizeBytes: 10_240,
  liveReply: null,
  panelAvailable: true,
  openFilesInBrowser: true,
};

test("one page written in this app session opens on its own", () => {
  assert.equal(sandboxHtmlAutoOpen(live), "open");
});

test("a chat loaded from history never opens its pages", () => {
  assert.equal(sandboxHtmlAutoOpen({ ...live, messageCreatedAtMs: null }), "never");
  assert.equal(sandboxHtmlAutoOpen({ ...live, messageCreatedAtMs: 3_999 }), "never");
  assert.equal(sandboxHtmlAutoOpen({ ...live, messageCreatedAtMs: 4_000 }), "open");
});

test("a result that wrote several pages opens none of them", () => {
  assert.equal(sandboxHtmlAutoOpen({ ...live, htmlFileCount: 2 }), "never");
  assert.equal(sandboxHtmlAutoOpen({ ...live, htmlFileCount: 0 }), "never");
});

test("a very large page stays a card until it is asked for", () => {
  assert.equal(sandboxHtmlAutoOpen({ ...live, fileSizeBytes: AUTO_OPEN_MAX_BYTES }), "open");
  assert.equal(sandboxHtmlAutoOpen({ ...live, fileSizeBytes: AUTO_OPEN_MAX_BYTES + 1 }), "never");
  // A result that gave no size opens as before.
  assert.equal(sandboxHtmlAutoOpen({ ...live, fileSizeBytes: null }), "open");
});

test("the card waits for the browser panel, and the files preference can decline", () => {
  assert.equal(sandboxHtmlAutoOpen({ ...live, panelAvailable: false }), "wait");
  assert.equal(sandboxHtmlAutoOpen({ ...live, openFilesInBrowser: false }), "declined");
  // No panel to open in: the preference is not consulted yet.
  assert.equal(sandboxHtmlAutoOpen({ ...live, panelAvailable: false, openFilesInBrowser: false }), "wait");
});

test("in a reply with live pages a page waits for the end, and doesn't open if the reply shows it", () => {
  assert.equal(sandboxHtmlAutoOpen({ ...live, liveReply: "writing" }), "wait");
  assert.equal(sandboxHtmlAutoOpen({ ...live, liveReply: "writing", openFilesInBrowser: false }), "wait");
  assert.equal(sandboxHtmlAutoOpen({ ...live, liveReply: "showsPage" }), "never");
  assert.equal(sandboxHtmlAutoOpen({ ...live, liveReply: "writing", messageCreatedAtMs: 3_999 }), "never");
  assert.equal(sandboxHtmlAutoOpen({ ...live, liveReply: "writing", htmlFileCount: 2 }), "never");
});

test("a file that is gone reads as missing, anything else as a failure", () => {
  assert.equal(sandboxOpenFailure(new Error("HTTP 404")), "missing");
  assert.equal(sandboxOpenFailure(new Error("HTTP 410")), "missing");
  for (const error of [new Error("HTTP 500"), new Error("HTTP 401"), new Error("HTTP 403"), new TypeError("Failed to fetch"), "HTTP 404", null]) {
    assert.equal(sandboxOpenFailure(error), "failed");
  }
});

test("the default-browser limit is the backend's page limit", () => {
  const routes = read("../../backend/routes/inference.py");
  assert.match(routes, /_ARTIFACT_PAGE_MAX_BYTES = 8 \* 1024 \* 1024\b/);
  assert.equal(EXTERNAL_PAGE_MAX_BYTES, 8 * 1024 * 1024);
});
