// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";

import {
  type MessageWithFiles,
  loadSavedPage,
  savedPages,
} from "../src/features/chat/live/python-page.ts";

const hash = (text: string) => createHash("sha256").update(text).digest("hex");
const [ONE, TWO] = [hash("one"), hash("two")];

type Entry = { name: string; version?: string; edited?: true };

const text = (value: string) => ({ type: "text", text: value });
const call = (toolName: string, files: readonly Entry[], sessionId = "chat") => ({
  type: "tool-call",
  toolName,
  result: { text: "", images: [], sessionId, files: files.map((file) => ({ size: 1, ...file })) },
});
const saves = (name: string, version?: string, sessionId?: string) =>
  call("python", [version ? { name, version } : { name }], sessionId);

const chat = (...replies: (readonly { type: string }[])[]): MessageWithFiles[] =>
  replies.map((parts, index) => ({ id: `m${index}`, metadata: { custom: { responseDetails: { sessionId: "chat" } } }, parts }));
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
  assert.equal(await loadSavedPage([{ ...now, version: TWO }], fetchFile), "fileMissing");
  assert.equal(await loadSavedPage([], fetchFile), "fileMissing");
});
