// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";

import {
  type MessageWithFiles,
  loadSavedPage,
  savedPageKey,
  savedPages,
  showsPage,
} from "../src/features/chat/live/python-page.ts";

const hash = (text: string) => createHash("sha256").update(text).digest("hex");
const [ONE, TWO, THREE] = [hash("one"), hash("two"), hash("three")];

type Entry = { name: string; version?: string; edited?: true };

const text = (value: string) => ({ type: "text", text: value });
/** A tool call with the files it listed. */
const call = (toolName: string, files: readonly Entry[], sessionId = "chat") => ({
  type: "tool-call",
  toolName,
  result: { text: "", images: [], sessionId, files: files.map((file) => ({ size: 1, ...file })) },
});
const saves = (name: string, version?: string, sessionId?: string) =>
  call("python", [version ? { name, version } : { name }], sessionId);
const block = (name: string, lang = "html") => `Here it is:\n\n\`\`\`${lang} live\n${name}\n\`\`\`\n`;

const chat = (...replies: (readonly { type: string }[])[]): MessageWithFiles[] =>
  replies.map((parts, index) => ({ id: `m${index}`, metadata: { custom: { responseDetails: { sessionId: "chat" } } }, parts }));
/** What a block that stands at the end of the last reply means. */
const find = (name: string, ...replies: (readonly { type: string }[])[]) => {
  const last = replies.length - 1;
  return savedPages(name, chat(...replies), `m${last}`, replies[last].length);
};

test("only a block that holds nothing but a file name means a saved page", () => {
  const messages = chat([saves("beam.html", ONE)]);
  for (const source of ["<p>beam.html</p>", "beam", "beam.html\nother.html", "https://example.com/beam.html", "notes.txt"]) {
    assert.equal(savedPages(source, messages, "m0", 1), null, source);
  }
  const page = { sessionId: "chat", file: "beam.html", version: ONE };
  for (const source of ["beam.html", " beam.html \n", "./beam.html", "/mnt/data/beam.html", "C:\\work\\beam.html", "sandbox:/beam.html"]) {
    assert.deepEqual(savedPages(source, messages, "m0", 1), [page], source);
  }
  assert.deepEqual(savedPages("beam.html", messages, "somewhere else", 1), []);
});

test("the whole path counts before the last part, and this reply before the earlier ones", () => {
  const file = (pages: ReturnType<typeof find>) => pages?.map(({ file, version }) => [file, version]);
  const two = call("python", [{ name: "a/plot.html", version: ONE }, { name: "b/plot.html", version: TWO }]);
  assert.deepEqual(file(find("a/plot.html", [two])), [["a/plot.html", ONE]]);
  assert.deepEqual(file(find("b/plot.html", [two])), [["b/plot.html", TWO]]);
  assert.deepEqual(file(find("plot.html", [saves("plot.html", ONE)], [saves("out/plot.html", TWO)])), [["out/plot.html", TWO]]);
  assert.deepEqual(
    file(find("plot.html", [saves("plot.html", ONE)], [saves("out/plot.html", TWO)], [text("Again:")])),
    [["plot.html", ONE]],
  );
});

test("a block means the newest page that was saved before it", () => {
  const reply = [saves("beam.html", ONE), text(block("beam.html")), saves("beam.html", TWO), text(block("beam.html")), saves("beam.html", THREE)];
  const at = (partIndex: number) => savedPages("beam.html", chat(reply), "m0", partIndex)?.map(({ version }) => version);
  assert.deepEqual([at(1), at(3), at(5)], [[ONE], [TWO], [THREE]]);
  const earlier = find("beam.html", [saves("beam.html", ONE)], [saves("beam.html", TWO)], [text("As before:")]);
  assert.deepEqual(earlier, [{ sessionId: "chat", file: "beam.html", version: TWO }]);
});

test("an edit counts as a new version of the page", () => {
  const edited = call("edit_file", [{ name: "beam.html", version: TWO, edited: true }]);
  assert.deepEqual(find("beam.html", [saves("beam.html", ONE), edited])?.[0].version, TWO);
  assert.deepEqual(find("beam.html", [saves("beam.html", ONE)], [edited])?.[0].version, TWO);
});

test("a fork reads the page from the folder it was saved in", () => {
  const fork: MessageWithFiles[] = [
    ...chat([saves("beam.html", ONE, "original")]),
    { id: "new", metadata: { custom: { responseDetails: { sessionId: "fork" } } }, parts: [text("Again:")] },
  ];
  assert.deepEqual(savedPages("beam.html", fork, "new", 1), [{ sessionId: "original", file: "beam.html", version: ONE }]);
  fork[1].parts = [saves("beam.html", TWO, "fork")];
  assert.deepEqual(savedPages("beam.html", fork, "new", 1), [{ sessionId: "fork", file: "beam.html", version: TWO }]);
});

test("a file that no list names is asked for as it is now", () => {
  const now = { sessionId: "chat", file: "beam.html" };
  assert.deepEqual(find("beam.html", [text("Here:")]), [now]);
  assert.deepEqual(find("out/beam.html", [call("python", [])]), [{ sessionId: "chat", file: "out/beam.html" }, now]);
  // A temporary chat keeps no copies, so its lists have no versions.
  assert.deepEqual(find("beam.html", [saves("beam.html")]), [now]);
  assert.deepEqual(find("beam.html", [saves("beam.html", "not a hash")]), [now]);
  // Nothing in the reply says which folder it had.
  assert.deepEqual(savedPages("beam.html", [{ id: "m0", parts: [text("Here:")] }], "m0", 1), []);
});

test("after a call that listed nothing, the file as it is now comes before the page of an earlier reply", () => {
  const earlier = { sessionId: "chat", file: "beam.html", version: ONE };
  const now = { sessionId: "chat", file: "beam.html" };
  const first = [saves("beam.html", ONE)];
  const running = { type: "tool-call", toolName: "terminal", result: undefined };
  assert.deepEqual(find("beam.html", first, [call("python", [])]), [now, earlier]);
  assert.deepEqual(find("beam.html", first, [running]), [now, earlier]);
  for (const parts of [[text("Here:")], [saves("data.csv")], [{ type: "tool-call", toolName: "web_search", result: "" }]]) {
    assert.deepEqual(find("beam.html", first, parts), [earlier]);
  }
  // A call after the block says nothing about it.
  assert.deepEqual(savedPages("beam.html", chat(first, [text("Here:"), call("python", [])]), "m1", 1), [earlier]);
});

test("the key comes from the hash in the list, and the server accepts it with a number behind it", () => {
  const key = savedPageKey({ sessionId: "chat", file: "beam.html", version: ONE });
  assert.equal(key, ONE.slice(0, 24));
  assert.match(`${key}-12`, /^[0-9a-z-]{1,32}$/);
  assert.equal(savedPageKey({ sessionId: "chat", file: "beam.html" }), null);
  assert.equal(savedPageKey(undefined), null);
});

test("a page opens beside the chat unless a live block of its reply shows it", () => {
  const call = saves("out/beam.html", ONE);
  const shows = (parts: Parameters<typeof showsPage>[0], file = "out/beam.html") => showsPage(parts, file, true);
  assert.equal(shows([call, text(block("out/beam.html"))]), true);
  assert.equal(shows([call, text(block("beam.html"))]), true);
  assert.equal(shows([text(block("beam.html")), saves("beam.html", ONE)], "beam.html"), true, "the block came first");
  assert.equal(shows([call, text(block("other.html"))]), false);
  assert.equal(shows([call, text("I saved out/beam.html.")]), false);
  assert.equal(shows([call, text(block("<p>beam</p>"))]), false);
});

test("a reply that shows a page from before its last change doesn't show it", () => {
  const shows = (...parts: Parameters<typeof showsPage>[0][number][]) => showsPage(parts, "beam.html", true);
  assert.equal(shows(saves("beam.html", ONE), text(block("beam.html")), saves("beam.html", TWO)), false);
  assert.equal(shows(saves("beam.html", ONE), saves("beam.html", TWO), text(block("beam.html"))), true);
  assert.equal(shows(saves("beam.html", ONE), text(block("beam.html")), saves("other.html", TWO)), true);
  assert.equal(shows(saves("beam.html", ONE), text(block("beam.html")), saves("beam.html")), true, "nobody can tell");
});

/** A server that knows the page as it is now, and one older version. */
function server(answers: Record<string, number | string>) {
  const asked: string[] = [];
  const fetchFile = async (address: string) => {
    const { pathname, searchParams } = new URL(address, "http://studio");
    assert.equal(pathname, "/api/inference/sandbox-page");
    const { session_id: session, filename, version = "now" } = Object.fromEntries(searchParams);
    asked.push([session, filename, version].join(" "));
    const answer = answers[`${filename} ${version}`] ?? 404;
    return typeof answer === "string" ? new Response(answer) : new Response("", { status: answer });
  };
  return { asked, fetchFile };
}

test("a page is loaded in its version, and only from the places it may be in", async () => {
  const page = { sessionId: "a chat", file: "out/ü 1.html", version: ONE };
  const { asked, fetchFile } = server({ [`out/ü 1.html ${ONE}`]: "<p>one</p>", "beam.html now": "<p>now</p>" });
  assert.deepEqual(await loadSavedPage([page], fetchFile), { ...page, source: "<p>one</p>" });
  assert.deepEqual(asked, [`a chat out/ü 1.html ${ONE}`]);
  const now = { sessionId: "chat", file: "beam.html" };
  assert.deepEqual(await loadSavedPage([{ sessionId: "chat", file: "mnt/data/beam.html" }, now], fetchFile), { ...now, source: "<p>now</p>" });
  // The page has changed since, and its copy is gone. The reply showed another one than there is now.
  assert.equal(await loadSavedPage([{ ...now, version: TWO }], fetchFile), "fileMissing");
  assert.equal(await loadSavedPage([], fetchFile), "fileMissing");
});

test("a page that is too large, or that the server can't give, isn't looked for elsewhere", async () => {
  const pages = [{ sessionId: "chat", file: "beam.html" }, { sessionId: "chat", file: "beam.html", version: ONE }];
  for (const [status, fault, times] of [[413, "fileTooLarge", 1], [500, "failed", 1], [403, "fileMissing", 2], [404, "fileMissing", 2]] as const) {
    const { asked, fetchFile } = server({ "beam.html now": status, [`beam.html ${ONE}`]: status });
    assert.equal(await loadSavedPage(pages, fetchFile), fault, String(status));
    assert.equal(asked.length, times, String(status));
  }
  assert.equal(await loadSavedPage(pages, () => Promise.reject(new TypeError("Failed to fetch"))), "failed");
});
