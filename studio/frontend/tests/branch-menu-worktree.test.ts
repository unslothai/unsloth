// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { create } from "zustand";

import { folderSession, sandboxSessionIdFor } from "../src/components/assistant-ui/sandbox-files.ts";
import * as draftFiles from "../src/features/chat/utils/draft-files.ts";
import * as projectFiles from "../src/features/chat/utils/project-files.ts";
import { sameBytes } from "../src/lib/same-bytes.ts";
import { loadWithStubs, type StubElement, stubJsxRuntime } from "./helpers/module-stubs.ts";

const { projectPlaceOf, withProjectPlace } = projectFiles;
const anyStub: unknown = new Proxy(() => anyStub, { get: (_, key) => (key === Symbol.toPrimitive ? () => "" : anyStub) });
const stubs = (own: Record<string, unknown>) =>
  new Proxy(own, { has: () => true, get: (target, name: string) => target[name] ?? anyStub });

function elements(node: unknown): StubElement[] {
  if (Array.isArray(node)) return node.flatMap(elements);
  if (!node || typeof node !== "object" || !("props" in node)) return [];
  const element = node as StubElement;
  return [element, ...elements(element.props.children)];
}

function worktreeMenu(attachments: { file?: File }[], messages: unknown[], moves = true) {
  const cleanups: (() => void)[] = [];
  const effects = { useEffect: (run: () => unknown) => void cleanups.push((run() as () => void) ?? (() => {})), useRef: (current: unknown) => ({ current }), createContext: () => ({}) };
  const chat = { thread: { isRunning: false, messages }, threadListItem: { id: "t" } };
  const summary = loadWithStubs<typeof import("../src/features/chat/components/chat-summary.tsx")>(
    new URL("../src/features/chat/components/chat-summary.tsx", import.meta.url),
    stubs({
      react: effects,
      zustand: { create },
      "@assistant-ui/react": {
        useAui: () => ({ composer: () => ({ getState: () => ({ attachments }) }) }),
        useAuiState: (select: (state: typeof chat) => unknown) => select(chat),
      },
      "../lib/chat-summary": { threadSources: () => [] },
      "../runtime-provider": { useChatActive: () => true },
    }),
  );
  summary.SummaryBridge();

  const started: string[] = [];
  const states: unknown[] = [];
  const { BranchMenu } = loadWithStubs<typeof import("../src/features/chat/components/branch-menu.tsx")>(
    new URL("../src/features/chat/components/branch-menu.tsx", import.meta.url),
    stubs({
      react: { ...effects, useEffect() {}, useState: (initial: unknown) => [states.length ? states.shift() : initial, () => {}] },
      "react/jsx-runtime": stubJsxRuntime(),
      "@assistant-ui/react": {
        useAui: () => ({ composer: () => assert.fail("requires an AuiProvider") }),
      },
      "@/components/assistant-ui/sandbox-files": { folderSession, sandboxSessionIdFor },
      "../hooks/use-chat-projects": { projectFolder: () => ({ sessionId: "project-shop@1" }), refreshChatProjects() {} },
      "@/lib/same-bytes": { sameBytes },
      "../api/project-git-api": { gitOpenWorktree: async () => ({ id: "shop-fix", name: "shop", folder: 2 }) },
      "../api/chat-api": {
        readProjectFile: async (id: string, path: string) => {
          assert.deepEqual([id, path], ["shop-fix", "letters/offer.md"]);
          return new Blob(["x"]);
        },
      },
      "../utils/draft-files": draftFiles,
      "../utils/project-files": projectFiles,
      "./chat-summary": summary,
      "./folder-chooser": {
        chatOnScreen: () => ({ onScreen: () => true }),
        useStartInProject: () => async (id: string, _chat: unknown, onUnsentMoved: () => void) => {
          started.push(id);
          if (moves) onUnsentMoved();
        },
      },
      "./git-common": {
        useGitAction: () => ({ busy: false, act: (run: () => Promise<void>) => run() }),
        useReplyElsewhere: () => false,
        useReplyRunning: () => false,
      },
    }),
  );
  const menu = elements(BranchMenu({ projectId: "shop", branch: "main" })).find(({ props }) => "act" in props)!;
  states.push("fix", { branches: [] });
  const rows = elements((menu.type as (props: unknown) => unknown)(menu.props));
  const row = rows.find(({ props }) => "data-new-worktree" in props)!;
  const open = async () => {
    (row.props.onSelect as () => void)();
    while (started.length === 0) await new Promise((resolve) => setImmediate(resolve));
    return started;
  };
  return { open, unmount: () => cleanups.forEach((run) => run()), summary };
}

const picked = (name = "offer.md", text = "x", sessionId = "project-shop@1") => withProjectPlace(new File([text], name), { sessionId, file: `letters/${name}` });

test("a new worktree opens from the browser overlay, and an unsent chat's project files follow", async () => {
  // One picked now, and one from a draft saved before places named the folder.
  const files = [picked(), picked("offer.md", "x", "project-shop")];
  const { open, unmount, summary } = worktreeMenu([{}, ...files.map((file) => ({ file }))], []);
  assert.deepEqual(await open(), ["shop-fix"]);
  for (const file of files) assert.deepEqual(projectPlaceOf(file), { sessionId: "project-shop-fix@2", file: "letters/offer.md" });
  unmount();
  assert.deepEqual(summary.unsentChatFiles(), []);
});

test("a chat with messages stays in its project, so its files do too", async () => {
  const file = picked();
  assert.deepEqual(await worktreeMenu([{ file }], [{}]).open(), ["shop-fix"]);
  assert.equal(projectPlaceOf(file)?.sessionId, "project-shop@1");
});

test("files of a chat that did not move to the new worktree stay in their project", async () => {
  const file = picked();
  await worktreeMenu([{ file }], [], false).open();
  assert.equal(projectPlaceOf(file)?.sessionId, "project-shop@1");
});

test("a file the new worktree does not have keeps its copy", async () => {
  const tracked = picked();
  const untracked = picked("data.parquet");
  await worktreeMenu([{ file: untracked }, { file: tracked }], []).open();
  assert.deepEqual([untracked, tracked].map((file) => projectPlaceOf(file)?.sessionId), ["project-shop@1", "project-shop-fix@2"]);
});

test("a file with uncommitted edits keeps its copy", async () => {
  const edited = picked("offer.md", "y");
  await worktreeMenu([{ file: edited }], []).open();
  assert.equal(projectPlaceOf(edited)?.sessionId, "project-shop@1");
});
