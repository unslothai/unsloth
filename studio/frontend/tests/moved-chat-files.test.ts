// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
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
import { loadWithStubs } from "./helpers/module-stubs.ts";

const ran = (toolName: string, sessionId: string) => ({
  type: "tool-call",
  toolName,
  result: { text: "Created", images: [], sessionId, files: [{ name: "budget.md", size: 9 }] },
});
const stamped = (sessionId?: string, parts: unknown[] = []) => ({
  metadata: { custom: { responseDetails: { sessionId } } },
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
  assert.deepEqual(link(stamped("project-p1"), null), project);
  assert.deepEqual(link(stamped(), "p1"), project);
  assert.deepEqual(link({ parts: [ran("mcp__files__read", "elsewhere")] }, "p1"), project);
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
    [{ sessionId: "project-p1", files }],
    named,
  );
  const listed = collectChatFiles([message], [current]).map(({ sandbox }) => sandbox);
  assert.deepEqual(listed, [
    { sessionId: "project-p1", name: "budget.md" },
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
    "./chat-thread-tombstones": { isChatThreadDeleted: () => false },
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
