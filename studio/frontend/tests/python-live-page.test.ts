// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { loadSavedPage, savedPages, withPictures } = await import("../src/features/chat/live/python-page.ts");

const VERSION = "a".repeat(64);
const PAGE = { sessionId: "chat", file: "beam.html", version: VERSION };

test("reopened pages and downloads never embed a replacement plot", async () => {
  const image = "c".repeat(64);
  const files = [{ name: "out/beam.html", version: VERSION, pictures: { "out/a b.png": image } }];
  const result = { text: "", images: [], sessionId: "project-p", folder: 3, files };
  const messages = [{ id: "m", parts: [{ type: "tool-call", toolName: "python", result }] }];
  const [page] = savedPages("beam.html", messages, "m", 1)!;
  const source = '<img src="a%20b.png">';
  const calls: string[] = [];
  const html = await withPictures(source, { ...page, sessionId: page.sessionId + "\u0000left" }, async (url) => {
    calls.push(String(url));
    return new Response(Uint8Array.of(137, 80, 78, 71), {
      headers: { "Content-Type": "image/png", "Content-Length": "4" },
    });
  });
  assert.equal(html, '<img src="data:image/png;base64,iVBORw==">');
  assert.deepEqual(calls, [`/api/inference/sandbox-page?session_id=project-p%403&filename=out%2Fa+b.png&version=${image}`]);
  const missing: string[] = [];
  const target = { ...page, onMissing: (path: string) => missing.push(path) };
  assert.equal(await withPictures(source, target, async () => new Response(null, { status: 404 })), '<img src="data:,">');
  assert.deepEqual(missing, ["a b.png"]);
});

test("only a block that holds nothing but a file name means a saved page", () => {
  const result = { text: "", images: [], sessionId: "chat", files: [{ name: "beam.html", size: 1, version: VERSION }] };
  const messages = [{ id: "m0", metadata: {}, parts: [{ type: "tool-call", toolName: "python", result }] }];
  for (const source of ["<p>beam.html</p>", "beam", "beam.html\nother.html", "https://example.com/beam.html", "notes.txt"]) {
    assert.equal(savedPages(source, messages, "m0", 1), null, source);
  }
  for (const source of [" beam.html \n", "./beam.html", "/mnt/data/beam.html", "C:\\work\\beam.html", "sandbox:/beam.html"]) {
    assert.deepEqual(savedPages(source, messages, "m0", 1), [PAGE], source);
  }
});

test("an exact path beats a recent basename, and ambiguous aliases aren't guessed", () => {
  const messages = ["one", "two"].map((id) => ({
    id,
    parts: [{
      type: "tool-call", toolName: "python",
      result: { text: "", images: [], sessionId: "chat", files: [{ name: id + "/index.html", size: 1, version: VERSION }] },
    }],
  }));
  assert.deepEqual(savedPages("./one/index.html", messages, "two", 1), [{ ...PAGE, file: "one/index.html" }]);
  assert.deepEqual(savedPages("index.html", messages, "two", 1), [{ sessionId: "chat", file: "index.html" }]);
});

test("a block uses the last plot written in its folder before that block", () => {
  const write = (folder: number, name: string, version: string) => ({
    type: "tool-call", toolName: "python",
    result: {
      text: "", images: [], sessionId: "project-p", folder,
      files: [{ name, version: name.endsWith(".html") ? VERSION : undefined, pictures: { "plot.png": version } }],
    },
  });
  const first = "b".repeat(64);
  const last = "c".repeat(64);
  const messages = [
    { id: "m1", parts: [write(3, "beam.html", first), write(3, "plot.png", last), write(4, "plot.png", VERSION)] },
    { id: "m2", parts: [write(3, "plot.png", VERSION)] },
  ];
  const picture = (id: string, end: number) => savedPages("beam.html", messages, id, end)?.[0]?.pictures?.["plot.png"];
  assert.equal(picture("m1", 1), first);
  assert.equal(picture("m1", 3), last);
  assert.equal(picture("m2", 1), VERSION);
  assert.equal(picture("m1", 1), first);
});

test("a calculation with no output files keeps the version from the earlier reply", () => {
  const messages = [[{ name: "beam.html", version: VERSION }], []].map((files, i) => ({
    id: String(i),
    parts: [{ type: "tool-call", toolName: "python", result: { text: "4", images: [], sessionId: "chat", files } }],
  }));
  assert.deepEqual(savedPages("beam.html", messages, "1", 1), [PAGE]);
});

test("a regenerated report outside the visible file cards beats the old version", () => {
  const result = { text: "", images: [], sessionId: "chat" };
  const version = "b".repeat(64);
  const messages = [[{ name: "beam.html", version: VERSION }], [
    { name: "detail.html", otherPages: { "beam.html": version } },
  ]].map((files, i) => ({
    id: String(i),
    parts: [{ type: "tool-call", toolName: "python", result: { ...result, files } }],
  }));
  assert.deepEqual(savedPages("beam.html", messages, "1", 1), [{ ...PAGE, version }]);
});

test("a listed project page stays in its original folder", () => {
  const result = { text: "", images: [], sessionId: "project-p", folder: 3, files: [{ name: "beam.html", version: VERSION }] };
  const messages = [{ id: "m", parts: [{ type: "tool-call", toolName: "python", result }] }];
  assert.deepEqual(savedPages("beam.html", messages, "m", 1), [{ ...PAGE, sessionId: "project-p@3" }]);
});

test("a shared write invalidates earlier reports until the next receipt", async () => {
  const { extractCreatedFiles } = await import("../src/components/assistant-ui/sandbox-files.ts");
  const tool = (output: string) => ({
    type: "tool-call", toolName: "python",
    result: { images: [], sessionId: "project-p", ...extractCreatedFiles(output) },
  });
  const report = tool('ok\n__FILES__:' + JSON.stringify([{ name: "report.html", version: VERSION }]));
  const parts = [tool("no changes"), tool("overlap\n__FILES__:[]"), report];
  const messages = [{ id: "a", parts: [report] }, { id: "b", parts }];
  const page = (end: number) => savedPages("report.html", messages, "b", end);
  assert.equal(page(1)?.[0].version, VERSION);
  assert.deepEqual(page(2), []);
  assert.equal(page(3)?.[0].version, VERSION);
  assert.deepEqual(savedPages("report.html", [{ id: "a", parts: [report, parts[1]] }], "a", 2), []);
});

test("project calls without file receipts cannot claim the last writer's report", async () => {
  const reply = (files: { name: string }[]) => [{
    id: "m", parts: [{ type: "tool-call", toolName: "python",
      result: { text: "", images: [], sessionId: "project-p", folder: 3, files } }],
  }];
  const calls: string[] = [];
  for (const name of ["report.html", "out/report.html"]) {
    const pages = savedPages(name, reply([]), "m", 1)!;
    const result = await loadSavedPage(pages, async (url) => {
      calls.push(url);
      return new Response("other calculation");
    });
    assert.equal(result, "fileMissing");
  }
  assert.deepEqual(calls, []);
  assert.deepEqual(savedPages("report.html", reply([{ name: "report.html" }]), "m", 1),
    [{ sessionId: "project-p@3", file: "report.html" }]);
});

test("a saved page uses the same HTML decoding as the file preview", async () => {
  const source = "<title>Café</title><script>show()</script>";
  const read = async () => new Response(Buffer.from("\uFEFF" + source, "utf16le"));
  assert.deepEqual(await loadSavedPage([PAGE], read), { ...PAGE, source });
});

test("an oversized or unreadable page never resolves to a later file of the same name", async () => {
  for (const file of [
    { name: "beam.html", size: 8 * 1024 * 1024 + 1 },
    { name: "beam.html", size: 5, version: "unavailable" },
    { name: "detail.html", otherPages: { "beam.html": "too-large" } },
  ]) {
    const result = { text: "", images: [], sessionId: "chat", files: [file] };
    const messages = [{ id: "m", parts: [{ type: "tool-call", toolName: "python", result }] }];
    const pages = savedPages("beam.html", messages, "m", 1);
    assert.ok(pages);
    const fault = await loadSavedPage(pages, async () => new Response("replacement"));
    assert.equal(fault, file.version ? "fileMissing" : "fileTooLarge");
  }
});

test("a page is loaded in its version, or not at all", async () => {
  const asked: string[] = [];
  const answer = (status: number) => async (address: string) => {
    asked.push(new URL(address, "http://studio").search);
    return new Response("<p>one</p>", { status });
  };
  assert.deepEqual(await loadSavedPage([PAGE], answer(200)), { ...PAGE, source: "<p>one</p>" });
  assert.ok(asked[0].includes(`version=${VERSION}`), asked[0]);
  assert.equal(await loadSavedPage([PAGE], answer(404)), "fileMissing");
});
