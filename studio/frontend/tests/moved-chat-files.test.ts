// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import vm from "node:vm";

import * as sandboxFiles from "../src/components/assistant-ui/sandbox-files.ts";
import {
  extractCreatedFiles,
  markdownSandboxImageSrc,
  markdownSandboxLinkHref,
  replySandboxSession,
  sandboxSessionIdFor,
} from "../src/components/assistant-ui/sandbox-files.ts";
import {
  collectChatFiles,
  filesNamedElsewhere,
  withoutMovedCopies,
} from "../src/features/chat/lib/chat-files.ts";
import { en } from "../src/i18n/locales/en.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";
import { jsxRuntime, open, type Props, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const toolArgs = await import("../src/components/assistant-ui/tool-arg-text.ts");
const { createGenerationToolRecovery } = await import("../src/features/chat/utils/generation-tool-recovery.ts");

const ran = (toolName: string, sessionId: string, folder?: number) => ({
  type: "tool-call",
  toolName,
  result: { text: "Created", images: [], sessionId, files: [{ name: "budget.md", size: 9 }], ...(folder === undefined ? {} : { folder }) },
});
const stamped = (sessionId?: string, parts: unknown[] = [], folder?: number) => ({
  metadata: { custom: { responseDetails: { sessionId, folder } } },
  parts,
});

test("a reply's bare links and pictures stay with the folder it ran in", () => {
  const link = (message: Parameters<typeof replySandboxSession>[0], projectId: string | null) => {
    const threadId = replySandboxSession(message) ?? sandboxSessionIdFor("chat", projectId);
    const scope = { threadId, projectId: null };
    return [markdownSandboxLinkHref("budget.md", scope), markdownSandboxImageSrc("a.png", scope)];
  };
  const own = ["/api/inference/sandbox/chat/budget.md", "/api/inference/sandbox/chat/a.png"];
  const project = own.map((url) => url.replace("/chat/", "/project-p1/"));
  assert.deepEqual(link(stamped("chat"), "p1"), own);
  assert.deepEqual(link({ parts: [ran("edit_file", "chat")] }, "p1"), own);
  assert.deepEqual(link(stamped("project-p1"), null), project.map((url) => url.replace("p1", "p1%400")));
  assert.deepEqual(link(stamped(), "p1"), project);
  assert.deepEqual(link({ parts: [ran("mcp__files__read", "elsewhere")] }, "p1"), project);
});

test("the page reads the folder a call ran in off its result, and nothing else", () => {
  const files = '\n__FILES__:[{"name":"a.png","size":1}]';
  const images = '\n__IMAGES__:["a.png"]';
  const made = [{ name: "a.png", size: 1 }];
  assert.deepEqual(extractCreatedFiles(`ok\n__FOLDER__:2${files}${images}`), { text: `ok${images}`, files: made, folder: 2 });
  assert.deepEqual(extractCreatedFiles("Edited ./a.md (1 replacement)\n__FOLDER__:0"), { text: "Edited ./a.md (1 replacement)", files: [], folder: 0 });
  assert.deepEqual(extractCreatedFiles(`ok${files}`), { text: "ok", files: made });
  assert.deepEqual(extractCreatedFiles("\n__FOLDER__:1 is what it printed"), { text: "\n__FOLDER__:1 is what it printed", files: [] });
});

test("a DataFrame leaves the text and sits beside the files", () => {
  const table = { shape: [150, 3], index: ["station"], columns: ["Town", "Rain"], dtypes: ["str", "float64"], rows: [["300", "Hill\u2028top", "37.2"]] };
  const line = (value: unknown) => `\n__TABLE__:${JSON.stringify(value)}`;
  const files = '\n__FILES__:[{"name":"a.png","size":1}]';
  const images = '\n__IMAGES__:["a.png"]';
  assert.deepEqual(extractCreatedFiles(`ok${line(table)}`), { text: "ok", files: [], table });
  assert.deepEqual(extractCreatedFiles(`ok${line(table)}\n__FOLDER__:2${files}${images}`), {
    text: `ok${images}`, files: [{ name: "a.png", size: 1 }], folder: 2, table,
  });
  for (const bad of [{ ...table, rows: [["300"]] }, { ...table, shape: [0, 3] }, { ...table, index: Array(51).fill(""), rows: [Array(53).fill("")] }, { ...table, columns: [1, 2] }, null, {}])
    assert.deepEqual(extractCreatedFiles(`ok${line(bad)}`), { text: `ok${line(bad)}`, files: [] });
  assert.equal(extractCreatedFiles("ok\n__TABLE__:{").text, "ok\n__TABLE__:{");
});

test("a reply shows the files of the folder its calls ran in, whatever the project uses now", () => {
  const project = "project-p1";
  const at = (message: Parameters<typeof replySandboxSession>[0], partIndex?: number) => replySandboxSession(message, partIndex);
  assert.equal(at(stamped(project, [ran("python", project)])), "project-p1@0");
  assert.equal(at(stamped(project, [ran("python", project, 2)], 1)), "project-p1@2");
  assert.equal(at(stamped(project, [], 1)), "project-p1@1");
  assert.equal(at(stamped("chat", [ran("python", "chat")])), "chat");
  const twice = stamped(project, [ran("python", project, 1), { type: "text" }, ran("terminal", project, 2), { type: "text" }], 1);
  assert.deepEqual([at(twice, 1), at(twice, 3)], ["project-p1@1", "project-p1@2"]);
  const firstChange = { parts: [ran("python", project), { type: "text" }, ran("python", project, 1), { type: "text" }] };
  assert.deepEqual([at(firstChange, 1), at(firstChange, 3)], ["project-p1@0", "project-p1@1"]);
  assert.equal(at(stamped(project, [{ type: "text" }, ran("python", project, 2)], 1), 0), "project-p1@1");

  const scope = { threadId: "project-p1@2", projectId: null };
  const url = "/api/inference/sandbox/project-p1%402";
  assert.equal(markdownSandboxLinkHref("budget.md", scope), `${url}/budget.md`);
  assert.equal(markdownSandboxImageSrc("/api/inference/sandbox/project-p1/a.png", scope), `${url}/a.png`);
  assert.equal(markdownSandboxImageSrc(`${url}/a.png`, { threadId: "chat", projectId: "p1" }), `${url}/a.png`);
  assert.equal(markdownSandboxImageSrc("/api/inference/sandbox/chat/a.png", scope), "/api/inference/sandbox/chat/a.png");

  const reply = (id: string, folder?: number) => ({ id, role: "assistant", content: [ran("python", project, folder)] });
  const listed = collectChatFiles(
    [reply("m1"), reply("m2", 1), reply("m3", 0)],
    [{ sessionId: "project-p1@1", files: [{ name: "budget.md", size: 9 }] }],
  );
  assert.deepEqual(listed.map(({ sandbox }) => sandbox?.sessionId), ["project-p1@0", "project-p1@1"]);
  const older = collectChatFiles(
    [reply("m1"), reply("m2", 1)],
    [{ sessionId: "project-p1@1", files: [{ name: "budget.md", size: 9 }] }],
    ["project-p1@0", "project-p1@1"],
  );
  assert.deepEqual(older.map(({ sandbox }) => sandbox?.sessionId), ["project-p1@1"]);
});

test("an edit offers its file when the last row for it opens another folder", () => {
  type Row = [name: string, sessionId: string, folder?: number];
  const edit = ([name, sessionId, folder]: Row, rows: Row[], unmarkedFolder?: number) => {
    const history = rows.map(([file, ranIn, at]) => {
      const row = ran("python", ranIn, at);
      return { content: [{ type: "text", text: file }, { ...row, result: { ...row.result, files: [{ name: file, size: 9 }] } }] };
    });
    const carried: { part: unknown; at: number }[] = [];
    const { apply } = createGenerationToolRecovery(carried, "run", 0, undefined, history, () => unmarkedFolder);
    const mark = folder === undefined ? "" : `\n__FOLDER__:${folder}`;
    ["a", "b"].forEach((id, at) => {
      apply({ type: "tool_start", tool_call_id: id, tool_name: "edit_file", arguments: {} }, 0, 2 * at + 1, sessionId);
      apply({ type: "tool_end", tool_call_id: id, result: `Edited ./${name} (1 replacement)\n-4\n+5${mark}` }, 0, 2 * at + 2, sessionId);
    });
    return carried.map(({ part }) => (part as { result: { files: { name: string }[] } }).result.files.map((file) => file.name));
  };
  const [chat, p1, p2] = ["chat", "project-p1", "project-p2"];
  const offered = (name: string) => [[name], []];
  const nothing = [[], []];

  assert.deepEqual(edit(["plan.md", p1], [["plan.md", chat]]), offered("plan.md"));
  assert.deepEqual(edit(["plan.md", chat], [["plan.md", p1]]), offered("plan.md"));
  assert.deepEqual(edit(["plan.md", p2], [["plan.md", chat], ["plan.md", p1]]), offered("plan.md"));
  assert.deepEqual(edit(["plan.md", chat], [["plan.md", chat], ["plan.md", p1]]), offered("plan.md"));
  assert.deepEqual(edit(["a/plan (2).md", p1], [["a/plan.md", chat]]), offered("a/plan (2).md"));
  assert.deepEqual(edit(["plan (2).md", p1], [["plan (2).md", chat], ["plan.md", p1]]), offered("plan (2).md"));
  assert.deepEqual(edit(["plan (2).md", p1], [
    ["plan.md", chat], ["plan (2).md", p1], ["plan (3).md", p2],
  ]), offered("plan (2).md"));
  assert.deepEqual(edit(["plan (2).md", p1], [["plan (3).md", p2]]), nothing);
  assert.deepEqual(edit(["plan (2).md", p1], [["plan.md", chat], ["plan (3).md", p2], ["plan (2).md", p1]]), nothing);

  assert.deepEqual(edit(["plan.md", chat], [["plan.md", chat]]), nothing);
  assert.deepEqual(edit(["plan.md", p1], [["plan.md", chat], ["plan.md", p1]]), nothing);
  assert.deepEqual(edit(["b/plan.md", p1], [["a/plan.md", chat]]), nothing);
  assert.deepEqual(edit(["README.md", p1], [["plan.md", chat]]), nothing);
  assert.deepEqual(edit(["budget (2025).csv", p1], [["budget (2024).csv", chat]]), nothing);
  assert.deepEqual(edit(["plan.md", p1], []), nothing);

  assert.deepEqual(edit(["plan.md", p1, 1], [["plan.md", p1]]), offered("plan.md"));
  assert.deepEqual(edit(["plan.md", p1, 1], [["plan.md", p1]], 1), nothing);
  assert.deepEqual(edit(["plan.md", p1, 1], [["plan.md", p1, 1]]), nothing);
});

test("an edit replayed after it was saved keeps the row of its file", () => {
  const carried: { part: unknown; at: number }[] = [];
  const history = [{ content: [ran("python", "chat")] }];
  const { apply } = createGenerationToolRecovery(carried, "run", 0, undefined, history, () => undefined);
  const end = { type: "tool_end", tool_call_id: "a", result: "Edited ./budget.md (1 replacement)" };
  apply({ type: "tool_start", tool_call_id: "a", tool_name: "edit_file", arguments: {} }, 0, 1, "project-p1");
  for (const seq of [2, 3]) {
    apply(end, 0, seq, "project-p1");
    assert.deepEqual(carried.map(({ part }) => (part as { result: { files: { name: string }[] } }).result.files.map(({ name }) => name)), [["budget.md"]]);
  }
});

test("messages stored without content do not stop the row of a moved file", () => {
  const result = { text: "Edited ./budget.md (1 replacement)", files: [], sessionId: "project-p1" };
  const history = [{ content: null }, { content: [null, ran("python", "chat")] }, { content: "Hi" }];
  assert.deepEqual(sandboxFiles.withRowAfterMove("edit_file", result, history).files.map(({ name }) => name), ["budget.md"]);
});

test("a live answer offers the file it changed in another folder, once", async () => {
  const previous = globalThis.window;
  Object.assign(globalThis, { window: new EventTarget() });
  const projects = loadWithStubs<typeof import("../src/features/chat/hooks/use-chat-projects.ts")>(
    new URL("../src/features/chat/hooks/use-chat-projects.ts", import.meta.url),
    new Proxy<Record<string, unknown>>(
      {
        "@/components/assistant-ui/sandbox-files": sandboxFiles,
        "../utils/chat-history-storage": { listStoredChatProjects: async () => [0, 1].map((unmarkedFolder) => ({ id: `p${unmarkedFolder + 1}`, folder: 1, unmarkedFolder, lastActivityAt: 1 })) },
      },
      { has: () => true, get: (known, name: string) => known[name] ?? {} },
    ),
  );
  projects.refreshChatProjects();
  await new Promise(setImmediate);
  globalThis.window = previous;

  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const from = adapter.indexOf('} else if (toolEvent.type === "tool_end") {');
  const slice = adapter.slice(from, adapter.indexOf("const nextArgs =", from));
  const { outputText } = ts.transpileModule(`async function receive(toolEvent) { if (false) { ${slice} return parsedResult; } } }`, { compilerOptions: { target: ts.ScriptTarget.ES2022 } });
  const noop = () => undefined;
  const store = new Proxy({ toolLiveOutput: {} } as Record<string, unknown>, { get: (known, name: string) => known[name] ?? noop });
  const run = (parts: object[], earlier: object[], sandboxSessionId: string) =>
    vm.runInNewContext(`${outputText}; receive`, {
      ...sandboxFiles,
      unmarkedFolder: projects.unmarkedFolder,
      rawMessages: [{ content: [{ type: "text", text: "Hi" }] }, { content: earlier }],
      toolCallParts: parts,
      sandboxSessionId,
      resolveToolPartId: (id: string) => id,
      liveThreadKey: noop, scopedToolOutputKey: noop, serverCancel: noop, shouldPreserveFullOutput: noop, parseLiveToolArgsFor: noop,
      runtime: { clearLiveGenerationForThread: noop }, googleReviews: new Map(), toolConfirmationIdsByBackendId: new Map(), toolPartIdByBackendId: new Map(),
      runToolLiveOutputKeys: new Set(), unparsedLiveArgs: new Set(), liveArgsTextById: new Map(), toolOutputBuffer: { flush: noop },
      useChatRuntimeStore: { getState: () => store },
      extractMcpUiEnvelope: (text: string) => ({ text }), splitMcpImages: noop, isMcpImageToolResult: noop, SEARCH_IMAGE_TOOL: "search_images",
    }) as (event: object) => Promise<{ files: { name: string }[] }>;
  const edit = { type: "tool_end", result: "Edited ./budget.md (1 replacement)\n-4\n+5" };
  const offered = async (earlier: object[], sessionId: string, mark = "") => {
    const parts: { toolCallId: string; toolName: string; result?: unknown }[] = ["a", "b"].map((toolCallId) => ({ toolCallId, toolName: "edit_file" }));
    const receive = run(parts, earlier, sessionId);
    for (const part of parts) part.result = await receive({ ...edit, result: edit.result + mark, tool_call_id: part.toolCallId });
    return parts.map(({ result }) => (result as { files: { name: string }[] }).files.map(({ name }) => name));
  };
  assert.deepEqual(await offered([ran("python", "chat")], "project-p1"), [["budget.md"], []]);
  assert.deepEqual(await offered([ran("python", "chat")], "chat"), [[], []]);
  assert.deepEqual(await offered([ran("python", "project-p1")], "project-p1", "\n__FOLDER__:1"), [["budget.md"], []]);
  assert.deepEqual(await offered([ran("python", "project-p2")], "project-p2", "\n__FOLDER__:1"), [[], []]);
});

test("the row of a changed file says so", async () => {
  const pass = (props: unknown) => (props as Props | undefined)?.children;
  const known: Props = {
    react: { ...react, memo: (component: unknown) => component },
    "react/jsx-runtime": jsxRuntime,
    "@/components/assistant-ui/sandbox-files": sandboxFiles,
    "@/components/assistant-ui/use-side-session": { useSideSession: (sessionId: string) => sessionId },
    "./tool-arg-text": toolArgs,
    "./tool-activity-open-state": await import(
      "../src/components/assistant-ui/tool-activity-open-state.ts"
    ),
    "@/lib/api-base": { isTauri: false },
    "@/i18n": { useT: () => (key: string) => key },
  };
  const load = (name: string) =>
    loadWithStubs<Props>(
      new URL(`../src/components/assistant-ui/${name}.tsx`, import.meta.url),
      new Proxy(known, { has: () => true, get: (_target, path: string) => known[path] ?? new Proxy({}, { get: () => pass }) }),
    );
  known["@/components/assistant-ui/sandbox-files-view"] = load("sandbox-files-view");
  const { ToolFallback } = load("tool-fallback");
  const label = async (text: string) => {
    const result = { ...ran("edit_file", "chat").result, text };
    const view = open(ToolFallback, () => ({ toolCallId: "a", toolName: "edit_file", argsText: "", result, status: { type: "complete" } }));
    await view.settle();
    view.close();
    return view.find("span").map(({ props }) => props.children).filter((text) => ["chatFiles.edited", "file created"].includes(text));
  };
  assert.deepEqual(await label("Edited ./budget.md (1 replacement)"), ["chatFiles.edited"]);
  assert.deepEqual(await label("Created budget.md (4 lines)"), ["file created"]);
});

test("the Files panel lists a file and its unchanged copy once", () => {
  const file = (name: string, size: number, modified: number) => ({ name, size, modified });
  const chat = {
    sessionId: "chat",
    files: [file("budget.md", 9, 100), file("plan.md", 5, 100), file("notes.md", 7, 100)],
  };
  const project = {
    sessionId: "project-p1",
    files: [file("budget.md", 9, 100), file("plan.md", 6, 200), file("notes.md", 7, 50)],
  };
  const { files } = withoutMovedCopies(project, [chat]);
  assert.deepEqual(files, [project.files[1], project.files[2]]);
  assert.deepEqual(withoutMovedCopies(project, []), project);
});

test("a file only the folder listing knows stays in the Files panel after leaving a project", () => {
  const files = ["budget.md", "frame-26.csv"].map((name) => ({ name, size: 9, modified: 100 }));
  const message = { id: "a", role: "assistant", content: [ran("python", "project-p1")] };
  const named = filesNamedElsewhere(collectChatFiles([message]), ["project-p2", "chat"]);
  const current = withoutMovedCopies(
    { sessionId: "project-p2", files },
    [{ sessionId: "chat", files: [] }],
    [{ sessionId: "project-p1@0", files }],
    named,
  );
  const listed = collectChatFiles([message], [current]).map(({ sandbox }) => sandbox);
  assert.deepEqual(listed, [
    { sessionId: "project-p1@0", name: "budget.md" },
    { sessionId: "project-p2", name: "frame-26.csv" },
  ]);
});

type Patch = { id: string; projectId: string | null };

const util = (name: string) => new URL(`../src/features/chat/utils/${name}.ts`, import.meta.url);

function storage(patchThread: (patch: Patch) => object) {
  const patches: Patch[] = [];
  const thread = (id: string) => ({ id, pairId: "pair", projectId: "old", createdAt: 1 });
  const none = { get: async () => undefined, toArray: async () => [] };
  const module = loadWithStubs<{
    moveStoredChatItemToProject: (
      item: { type: "single" | "compare"; id: string },
      projectId: string | null,
    ) => Promise<unknown>;
  }>(util("chat-history-storage"), {
    "../api/chat-api": {
      ChatThreadDeletedError: class extends Error {},
      listChatThreads: async () => [thread("left"), thread("right")],
      getChatThread: async (id: string) => thread(id),
      updateChatThread: async (id: string, { projectId }: { projectId: string | null }) => {
        patches.push({ id, projectId });
        return patchThread({ id, projectId });
      },
    },
    "../db": { DEXIE_DB_NAME: "unsloth-chat", db: { threads: none, messages: none } },
    "./chat-thread-tombstones": { isChatThreadDeleted: () => false, noteThreadsListed: () => {} },
    "./incognito-threads": { isThreadIncognito: () => false },
    "./thread-record-write-coordinator": loadWithStubs(
      util("thread-record-write-coordinator"),
      {},
    ),
    "../stores/fork-boundary-store": { setForkBoundary: () => {} },
  });
  return { move: module.moveStoredChatItemToProject, patches };
}

test("both chats of a comparison move, and what each left behind is passed on", async () => {
  const files = { kept: ["a.md"], renamed: { "budget.md": "budget (2).md" }, ownFolder: false };
  const { move, patches } = storage(({ id }) => (id === "right" ? { id, movedFiles: files } : { id }));
  const moved = await move({ type: "compare", id: "pair" }, "new");
  assert.deepEqual(moved, [files]);
  assert.deepEqual(patches, [
    { id: "left", projectId: "new" },
    { id: "right", projectId: "new" },
  ]);
});

test("a comparison whose second chat cannot move stays where it was", async () => {
  const { move, patches } = storage(({ id, projectId }) => {
    if (id === "right") throw new Error("No space left on device");
    return { id, projectId };
  });
  await assert.rejects(
    move({ type: "compare", id: "pair" }, "new"),
    /No space left/,
  );
  assert.deepEqual(patches.at(-1), { id: "left", projectId: "old" });
});

test("the toast names the files and says why they stayed", () => {
  const shown: [string, string][] = [];
  const { reportMovedFiles } = loadWithStubs<{ reportMovedFiles: (moved: object[]) => void }>(
    util("moved-files-toast"),
    {
      sonner: {
        toast: { info: (title: string, { description }: { description: string }) => shown.push([title, description]) },
      },
      "@/i18n": {
        translate: (key: string, values: Record<string, string> = {}) =>
          (en.shell.toast as Record<string, string>)[key.replace("shell.toast.", "")].replace(
            "{names}",
            values.names,
          ),
      },
    },
  );
  reportMovedFiles([]);
  assert.deepEqual(shown, []);
  const text = en.shell.toast;
  reportMovedFiles([
    { kept: [], renamed: { "budget.md": "budget (2).md" }, ownFolder: false },
    { kept: ["data/a.csv", "b.md", "c.md", "d.md"], renamed: { "budget.md": "budget (3).md" }, ownFolder: false },
  ]);
  reportMovedFiles([{ kept: ["b.md"], renamed: {}, ownFolder: true }]);
  assert.deepEqual(shown, [
    [
      "Copied under a new name: budget.md → budget (2).md, budget.md → budget (3).md",
      text.filesRenamedDescription,
    ],
    ["Not copied: a.csv, b.md, c.md +1", text.filesKeptDescription],
    ["Not copied: b.md", text.filesKeptOwnFolder],
  ]);
});

test("copy follows the Python table preview or the selected text view", () => {
  const table: sandboxFiles.TablePreview = {
    shape: [100, 1],
    index: ["", "row"],
    columns: ["Product"],
    dtypes: ["object"],
    rows: Array.from({ length: 60 }, (_, i) => ["A", String(i), `V${i}`]),
  };
  const summary = "V0 ... V99";
  const copy = sandboxFiles.pythonOutputForCopy;
  const lines = copy(summary, table, false).split("\n");
  assert.equal(lines.length, 61);
  assert.equal(lines[0], "\trow\tProduct");
  assert.equal(lines[60], "A\t59\tV59");
  assert.equal(copy(summary, table, true), summary);
  assert.equal(copy(summary, undefined, false), summary);
  table.rows = [["A", "1", 'red\t"large"\nitem']];
  assert.equal(copy(summary, table, false), '\trow\tProduct\nA\t1\t"red\t""large""\nitem"');
  table.rows = [];
  assert.equal(copy("Empty DataFrame", table, false), "Empty DataFrame");
});

test("the parts of a reply are read once however many text blocks ask", () => {
  let reads = 0;
  const parts = Array.from({ length: 40 }, (_, i) => ({
    ...ran("python", "project-p1", i),
    get toolName() {
      reads += 1;
      return "python";
    },
  }));
  const message = { parts };
  const answers = parts.map((_, i) => replySandboxSession(message, i));
  assert.deepEqual(answers, parts.map((_, i) => `project-p1@${Math.max(0, i - 1)}`));
  assert.equal(replySandboxSession(message), "project-p1@39");
  assert.equal(replySandboxSession(message, 99), "project-p1@39");
  assert.equal(reads, parts.length);
});
