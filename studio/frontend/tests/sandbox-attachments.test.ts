// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { create } from "zustand";

import { loadWithStubs } from "./helpers/module-stubs.ts";
import {
  completeTextAttachment,
  prepareQueuedPromptFiles,
  snapshotQueuedTextPrompt,
} from "../src/features/chat/utils/queued-text-attachments.ts";
import * as textAccept from "../src/features/chat/text-attachment-accept.ts";

const accept = await import("../src/features/chat/open-document-accept.ts");
const projectFiles = await import("../src/features/chat/utils/project-files.ts");
const annotations = await import("../src/features/chat/utils/document-annotations.ts");
const { TOOL_ONLY_ATTACHMENT_EXTENSIONS } = accept;
const uploads: string[] = [];
const originals = loadWithStubs<typeof import("../src/features/chat/attachment-originals.ts")>(
  new URL("../src/features/chat/attachment-originals.ts", import.meta.url),
  {
    "./api/chat-api": {
      uploadChatAttachmentOriginal: async (file: File) => {
        uploads.push(file.name);
        return { sha256: SHA, sizeBytes: 3 };
      },
    },
    "@/lib/audio-utils": {},
    "@/lib/base64-bytes": {},
    "./utils/project-files": projectFiles,
  },
);
const { persistAttachmentOriginals, reuseStagedUpload, withAttachmentOriginal } = originals;
const { sandboxAttachmentPath, sandboxReader, withSandboxAttachmentPaths } =
  loadWithStubs<typeof import("../src/features/chat/sandbox-attachments.ts")>(
    new URL("../src/features/chat/sandbox-attachments.ts", import.meta.url),
    {
      "./attachment-originals": originals,
      "./open-document-accept": accept,
      "./text-attachment-accept": textAccept,
      "./utils/document-annotations": annotations,
      "./utils/project-files": projectFiles,
    },
  );

const SHA = "ab".repeat(32);

// Same table as test_sandbox_attachment_paths_match_the_frontend in test_sandbox_files_and_storage_roots.py.
const PATHS: [string, string][] = [
  ["data.csv", "data.csv"],
  ["../deck?.pptx", "_deck_.pptx"],
  [" .hidden. ", "hidden"],
  ["季度".repeat(45) + ".xlsx", "季度".repeat(12) + "季.xlsx"],
  ["a".repeat(79) + " ." + "x".repeat(20), "a".repeat(79)],
  ["b".repeat(10) + "." + "x".repeat(100), "b".repeat(10)],
  ["..", "attachment"],
  ["e".repeat(100), "e".repeat(80)],
  ["CON.csv", "_CON.csv"],
  ["nul.tar.gz", "_nul.tar.gz"],
  ["com1", "_com1"],
  ["CONSOLE.txt", "CONSOLE.txt"],
];

test("the sandbox path is the server's, and its basename derives it again", () => {
  for (const [name, base] of PATHS) {
    const path = sandboxAttachmentPath(SHA, name);
    assert.equal(path, `.unsloth_attachments/abababababab/${base}`, name);
    assert.equal(sandboxAttachmentPath(SHA, base), path, name);
  }
});

type Part = { type: string; text: string };
const kept = (name: string, sha256: string) => ({
  name,
  content: [{ type: "text", text: name }] as Part[],
  original: { sha256, sizeBytes: 1 },
});

test("kept files across the history name their sandbox copy once each", () => {
  const [a, b, c] = ["a", "b", "c"].map((x) => x.repeat(64));
  const book = kept("book.csv", a!);
  const deck = kept("deck?.pptx", b!);
  const table = kept("t.parquet", c!);
  const notes = { name: "notes.txt", content: [] as Part[] };
  const messages = [
    { attachments: [notes, book] },
    { attachments: [] },
    { attachments: [deck, book, table] },
  ];
  const { messages: rendered, sandboxAttachments } =
    withSandboxAttachmentPaths(messages);
  assert.deepEqual(sandboxAttachments, [
    { sha256: b, name: "deck_.pptx" },
    { sha256: a, name: "book.csv" },
    { sha256: c, name: "t.parquet" },
  ]);
  assert.equal(rendered[0]!.attachments[0], notes);
  assert.equal(rendered[1], messages[1]);
  const text = (m: number, i: number) =>
    (rendered[m]!.attachments[i] as { content: Part[] }).content[0]!.text;
  assert.equal(
    text(2, 0),
    '[deck?.pptx: its text is below, so answer from it. For calculations, the python tool has the file at path = ".unsloth_attachments/bbbbbbbbbbbb/deck_.pptx"; fitz.open(path)]',
  );
  assert.equal(
    text(2, 2),
    '[t.parquet is saved at .unsloth_attachments/cccccccccccc/t.parquet in the python tool\'s working directory; open it with pandas.read_parquet(path), where path = ".unsloth_attachments/cccccccccccc/t.parquet"]',
  );
  assert.equal(book.content.length, 1);
});

test("an .epub's note follows its content: inlined text, or an older tool-only placeholder", () => {
  const inlined = {
    ...kept("book.epub", "d".repeat(64)),
    content: [{ type: "text", text: "<attachment name=book.epub>\nChapter one\n</attachment>" }],
  };
  const older = {
    ...kept("old.epub", "e".repeat(64)),
    content: [{ type: "text", text: "[old.epub: only the python tool can read this file]" }],
  };
  const { messages } = withSandboxAttachmentPaths([{ attachments: [inlined, older] }]);
  const note = (i: number) =>
    (messages[0]!.attachments[i] as { content: Part[] }).content[0]!.text;
  assert.match(note(0), /^\[book\.epub: its text is below/);
  assert.match(note(1), /^\[old\.epub is saved at /);
});

test("a thread past the request's limit carries its most recent files, not none", () => {
  const one = (i: number) => kept(`f${i}.parquet`, i.toString(16).padStart(64, "0"));
  const all = Array.from({ length: 70 }, (_, i) => ({ attachments: [one(i)] }));
  all.push({ attachments: [one(0)] });
  const { messages, sandboxAttachments } = withSandboxAttachmentPaths(all);
  assert.equal(sandboxAttachments.length, 64);
  assert.deepEqual(
    [sandboxAttachments[0]!.name, sandboxAttachments.at(-1)!.name],
    ["f7.parquet", "f0.parquet"],
  );
  assert.equal(messages[6]!.attachments[0], all[6]!.attachments[0]);
  assert.notEqual(messages[7]!.attachments[0], all[7]!.attachments[0]);
});

test("a document outside the kept types is uploaded only for the python tool", async () => {
  const send = (name: string, python: boolean, temporary = false, extra = {}) => {
    const file = new File(["a,b"], name);
    const pending = { id: "1", type: "document", name, file } as never;
    const complete = { id: "1", type: "document", name, content: [], ...extra } as never;
    return withAttachmentOriginal(pending, complete, temporary, 0, python);
  };
  const original = { sha256: SHA, sizeBytes: 3 };
  assert.deepEqual(await send("data.csv", false), { id: "1", type: "document", name: "data.csv", content: [] });
  assert.deepEqual((await send("data.csv", true) as { original?: unknown }).original, original);
  assert.ok("file" in (await send("a.pdf", false, true)));
  assert.ok("file" in (await send("a.pdf", true, true)));
  await send("t.parquet", true, false, { original });
  assert.deepEqual((await send("train.ipynb", false) as { original?: unknown }).original, original);
  assert.deepEqual(uploads, ["data.csv", "train.ipynb"]);
});

test("a queued text file is uploaded before the python sandbox request", async () => {
  const file = new File(["a,b"], "data.csv", { type: "text/csv" });
  await textAccept.readTextAttachmentOnce(file);
  const pending = {
    id: "queued",
    type: "document",
    name: file.name,
    contentType: file.type,
    file,
    status: { type: "requires-action", reason: "composer-send" },
  } as never;
  const queued = snapshotQueuedTextPrompt("analyze", [pending])!;
  const prepared = await prepareQueuedPromptFiles(
    queued,
    (source, complete) =>
      withAttachmentOriginal({ file: source }, complete, false, 0, true),
  );
  const { sandboxAttachments } = withSandboxAttachmentPaths([
    { attachments: prepared.attachments },
  ]);
  assert.deepEqual(sandboxAttachments, [
    { sha256: SHA, name: "data.csv" },
  ]);
});

test("only a python turn asks for copies, and every tool-only file has a reader", () => {
  const read = (path: string) =>
    readFileSync(new URL(`../src/features/chat/${path}`, import.meta.url), "utf8");
  assert.match(
    read("runtime-provider.tsx"),
    /withAttachmentOriginal\(\s*attachment,\s*await this\.delegate\.send\(attachment\),\s*incognito,\s*epoch,\s*pythonToolRunsInStudio\(\),\s*\)/,
  );
  const adapter = read("api/chat-adapter.ts");
  assert.match(
    adapter,
    /supportsStudioToolsForThisTurn &&\s*studioLocalCodeTools\.includes\("python"\)\s*\? withSandboxAttachmentPaths\(\s*survivingMessages,\s*sandboxSessionId && folderSession\(\{ sessionId: sandboxSessionId, folder: projectFolder \}\),\s*\)[^;]*;\s*(\/\/[^\n]*\n\s*)*(?:const|let) outboundMessages = (?:characterOutbound\(characterRun, )?renderedMessages/,
  );
  assert.equal(adapter.split("{ sandbox_attachments: sandboxAttachments }").length, 3);
  for (const extension of TOOL_ONLY_ATTACHMENT_EXTENSIONS.split(",")) {
    assert.ok(sandboxReader(`Data${extension.toUpperCase()}`), extension);
  }
  assert.equal(sandboxReader("logs.tar.gz"), "tarfile.open(path)");
  assert.equal(sandboxReader("report.odt"), null);
});

const answers = (question: string, order: string, change: string, after = "") =>
  `; answer ${question}, such as "how about ...?", "what if ...?", "how would this sound ...?", "could this be shorter?" or "suggest ...", with a suggestion and without changing the file; only when ${order}, such as "shorten this", "translate this" or "can you make this ...?", ${change}; when in doubt, as with "could this be shorter", only answer; a second version gets its own file${after}]`;

const projectFile = async () =>
  loadWithStubs<typeof import("../src/features/chat/api/project-file.ts")>(
    new URL("../src/features/chat/api/project-file.ts", import.meta.url),
    {
      zustand: { create },
      "@/components/assistant-ui/sandbox-files": await import("../src/components/assistant-ui/sandbox-files.ts"),
      "../hooks/use-chat-projects": { projectFolder: (id: string) => ({ sessionId: `project-${id}@1` }) },
      "@/features/library/file-name": { libraryFileType: () => "text/plain" },
      "./chat-api": { readProjectFile: async () => new Blob(["x"]) },
      "../utils/project-files": projectFiles,
    },
  );

async function sentFromProject(path: string, extra = {}) {
  const { attachProjectFile } = await projectFile();
  let file!: File;
  await attachProjectFile("chat", "shop", path, async (attached) => {
    file = attached;
    return true;
  });
  return sentAs(file, extra);
}

async function sentAs(file: File, extra = {}) {
  const { name } = file;
  const text = `<attachment name=${name}>\nx\n</attachment>`;
  const complete = { id: "1", type: "document", name, content: [{ type: "text", text }], ...extra } as never;
  const sent = await withAttachmentOriginal({ file }, complete, false, 0, true);
  return JSON.parse(JSON.stringify(sent)) as { content: Part[] };
}

const noteOf = (attachment: { content: Part[] }, sessionId?: string) =>
  withSandboxAttachmentPaths([{ attachments: [attachment] }], sessionId).messages[0]!.attachments[0]!.content[0]!.text;

test("a file picked from the project is read and changed at its place there", async () => {
  assert.equal(
    noteOf(await sentFromProject("website/menu/index.html"), "project-shop@1"),
    `[index.html: its text is below, so answer from it. For calculations, the python tool has the file at path = "website/menu/index.html"; only when the user asks to change this file, edit "website/menu/index.html" in the project; a new version gets its own file]`,
  );
  assert.match(noteOf(await sentFromProject("notes.md"), "project-shop@1"), /; only when the user asks to change this file, edit "notes\.md" in the project; a new version gets its own file\]$/);
  const uploaded = { original: { sha256: SHA, sizeBytes: 3 }, content: [{ type: "text", text: "[t.parquet: only the python tool can read this file]" }] };
  assert.match(
    noteOf(await sentFromProject("data/t.parquet", uploaded), "project-shop@1"),
    /^\[t\.parquet is saved at data\/t\.parquet in .*where path = "data\/t\.parquet"; only when the user asks to change this file, save your change to "data\/t\.parquet" in the project; a new version gets its own file\]$/,
  );
  assert.match(noteOf(await sentFromProject("letters/offer.docx"), "project-shop@1"), /; only when the user asks to change this file, save your change to "letters\/offer\.docx" in the project; a new version gets its own file\]$/);
});

test("a project file is named only while the folder it was picked in is in use, wherever it was picked", async () => {
  const picked = await sentFromProject("letters/offer.md");
  // As openProjectFile opens it in the side panel, and as a draft saved before places named the folder.
  const opened = { ...picked, projectPlace: { sessionId: "project-shop@1", file: "letters/offer.md" } };
  const saved = { ...picked, projectPlace: { sessionId: "project-shop", file: "letters/offer.md" } };
  const named = (sent: typeof picked, session: string) => noteOf(sent, session).includes('path = "letters/offer.md"; only when');
  assert.deepEqual([picked, opened, saved].map((sent) => named(sent, "project-shop@1")), [true, true, true]);
  assert.deepEqual([picked, opened].map((sent) => named(sent, "project-shop@2")), [false, false]);
});

/** The composer after `@` picks *paths*, each after its text, with what was sent for them. */
async function pickedInText(...picks: [text: string, path: string][]) {
  const known: Record<string, unknown> = {
    "@/features/browser": { useBrowserStore: { getState: () => ({ chat: "chat" }) } },
    "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => ({ activeProjectId: "shop" }) } },
    "@/features/chat/api/project-file": await projectFile(),
    "@/features/chat/utils/project-files": projectFiles,
    "./skill-mention-token": await import("../src/components/assistant-ui/skill-mention-token.ts"),
  };
  const { pickProjectFile } = loadWithStubs<typeof import("../src/components/assistant-ui/plus-menu-files.tsx")>(
    new URL("../src/components/assistant-ui/plus-menu-files.tsx", import.meta.url),
    new Proxy(known, { has: () => true, get: (_target, module: string) => known[module] ?? {} }),
  );
  Object.assign(globalThis, { requestAnimationFrame: () => 0 });
  const input = { value: "" };
  const files: File[] = [];
  for (const [text, path] of picks) {
    input.value += text;
    await pickProjectFile(path, { current: input as never }, (next) => void (input.value = next), async (file) => Boolean(files.push(file)), () => true);
  }
  return { text: input.value, attachments: await Promise.all(files.map((file) => sentAs(file))) };
}

const textSent = (text: string, sessionId: string, attachments: { content: Part[] }[]) =>
  withSandboxAttachmentPaths([{ content: [{ type: "text", text }], attachments }], sessionId).messages[0]!.content[0]!.text;
const ELSEWHERE = ["project-shop@2", "project-other@1", "thread-1"];

test("what Request edits wrote about a file from another folder has only its name", async () => {
  const picked = await sentFromProject("letters/offer.md");
  const edited = (edits: string, sessionId = "project-shop@1") => ({ ...picked, projectPlace: { sessionId, file: "letters/offer.md", edits } });
  for (const [edits, asked, named] of [
    ["Edit letters/offer.md: ", "Edit letters/offer.md: make this 12 euros", "Edit offer.md: make this 12 euros"],
    ["letters/offer.md bearbeiten: ", "Kurz bitte.\n\nletters/offer.md bearbeiten: 12 Euro", "Kurz bitte.\n\noffer.md bearbeiten: 12 Euro"],
    ["Edit letters/offer.md: ", "Edit letters/offer.md: save it to letters/offer.md here", "Edit offer.md: save it to letters/offer.md here"],
    ["Edit letters/offer.md: ", 'Edit letters/offer.md: quote "Edit letters/offer.md:"', 'Edit offer.md: quote "Edit letters/offer.md:"'],
  ] as const) {
    assert.equal(textSent(asked, "project-shop@1", [edited(edits)]), asked);
    for (const elsewhere of ELSEWHERE) assert.equal(textSent(asked, elsewhere, [edited(edits)]), named);
  }
  const again = "Edit letters/offer.md: shorten this";
  assert.equal(textSent(again, "project-shop@2", [edited("Edit letters/offer.md: "), edited("Edit letters/offer.md: ", "project-shop@2")]), again);
});

test("a path that an @ pick wrote becomes the name of a file from another folder, and typed ones stay", async () => {
  const one = await pickedInText(["", "letters/offer.md"]);
  const asked = `${one.text}Copy it to letters/offer.md in this folder, as Path("letters/offer.md") does`;
  assert.equal(textSent(asked, "project-shop@1", one.attachments), asked);
  for (const elsewhere of ELSEWHERE) {
    assert.equal(textSent(asked, elsewhere, one.attachments), `offer.md ${asked.slice(one.text.length)}`);
    // The pick's own words were changed, so nothing says which of these the user typed.
    for (const typed of ["Copy the attachment to letters/offer.md in this new folder", 'print(Path("letters/offer.md").read_text())', "letters/offer.md.bak", ""]) {
      assert.equal(textSent(typed, elsewhere, one.attachments), typed);
    }
  }
  const two = await pickedInText(["Compare letters/offer.md with", "letters/offer.md"], ["and", "old/letters/offer.md"]);
  assert.equal(two.text, "Compare letters/offer.md with letters/offer.md and old/letters/offer.md ");
  assert.equal(textSent(two.text, "project-shop@2", two.attachments), "Compare letters/offer.md with offer.md and offer.md ");
});

test("a file attached by Request edits is changed only when the user says so", async () => {
  const picked = await sentFromProject("letters/offer.md");
  const edited = { ...picked, projectPlace: { sessionId: "project-shop@1", file: "letters/offer.md", edits: "letters/offer.md bearbeiten: " } };
  assert.ok(
    noteOf(edited, "project-shop@1").endsWith(
      'path = "letters/offer.md"; "letters/offer.md bearbeiten:" only says which file is meant' + answers("a question or a wish for ideas", "the user tells you to change this file", 'edit "letters/offer.md" in the project'),
    ),
  );
  assert.equal(noteOf(edited, "project-shop@2"), noteOf(picked, "project-shop@2"));
});

test("a chat that left the project is not sent to the project's file", async () => {
  const sent = await sentFromProject("letters/offer.md");
  for (const session of ["project-other@1", "thread-1", undefined]) {
    assert.match(noteOf(sent, session), /at path = "\.unsloth_attachments\/[0-9a-f]{12}\/offer\.md"\]$/);
  }
});

test("marks name the file they are on, in the folder the chat works in", async () => {
  const items = [{ quote: "9 euros", request: "make this 12 euros" }];
  const marked = async (file: string, temporary = false, sessionId = "project-shop@1") => {
    const pending = projectFiles.withProjectPlace(
      annotations.createAnnotationsFile({ file: file.split("/").at(-1)!, items }),
      { sessionId, file },
    );
    const complete = completeTextAttachment({ id: "1", type: "document", name: pending.name, file: pending } as never, "");
    return (await withAttachmentOriginal({ file: pending }, complete, temporary, 0, true)) as unknown as { content: Part[] };
  };
  const sent = (attachment: { content: Part[] }, sessionId: string) =>
    withSandboxAttachmentPaths([{ attachments: [attachment] }], sessionId).messages[0]!.attachments[0]!.content.map(({ text }) => text);
  const named = (file: string, verb: string, reader = "", where = " in the project") =>
    `[${file.split("/").at(-1)!.replaceAll('"', " ")} is saved at ${file} in the python tool's working directory${reader}` +
    answers("a question or a wish for ideas above", "a request above tells you to change something", `${verb} ${JSON.stringify(file)}${where}`, '; now handle each "request" above');

  for (const [file, verb, reader] of [
    ["letters/offer-miller.md", "edit"],
    ["offer.docx", "save your change to", '; open it with docx.Document(path), where path = "offer.docx"'],
    ['übung $&/a "b" 日本.md', "edit"],
  ] as const) {
    const mark = await marked(file);
    const text = mark.content[0]!.text;
    const [copy, ...rest] = sent(mark, "project-shop@1");
    assert.match(copy!, /^\[annotations\.txt: .* at path = "\.unsloth_attachments\/[0-9a-f]{12}\/annotations\.txt"\]$/);
    assert.deepEqual(rest, [text, named(file, verb, reader)]);
    for (const elsewhere of ["project-shop@2", "project-other@1", "thread-1"]) {
      assert.deepEqual(sent(mark, elsewhere), [copy, text]);
    }
  }
  const temporary = await marked("letters/offer-miller.md", true);
  assert.deepEqual(sent(temporary, "project-shop@1"), [temporary.content[0]!.text, named("letters/offer-miller.md", "edit")]);
  const made = await marked("offer.md", true, "thread-1");
  assert.deepEqual(sent(made, "thread-1"), [made.content[0]!.text, named("offer.md", "edit", "", "")]);
});

test("a malformed stored hash is left out instead of failing the turn", () => {
  const message = { attachments: [{ name: "a.csv", original: { sha256: "NOT-HEX", sizeBytes: 1 } }] };
  assert.deepEqual(withSandboxAttachmentPaths([message]).sandboxAttachments, []);
});

test("saving a temporary chat stores a document it kept for the python tool", async () => {
  const file = new File(["a,b"], "data.csv");
  const [saved] = await persistAttachmentOriginals([{ id: "1", type: "document", name: "data.csv", content: [], file } as never], 0);
  assert.deepEqual((saved as { original?: unknown }).original, { sha256: SHA, sizeBytes: 3 });
  assert.ok(!("file" in (saved as object)));
});

test("a staged upload is sent again once it nears the originals sweep", () => {
  const now = 10 * 60 * 60 * 1000;
  assert.equal(reuseStagedUpload(now - 60_000, now), true);
  assert.equal(reuseStagedUpload(now - 31 * 60_000, now), false);
  assert.equal(reuseStagedUpload(undefined, now), false);
});
