// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as chatEdits from "../src/features/chat/lib/chat-edits.ts";
import * as stableList from "../src/features/chat/lib/stable-list.ts";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

type Message = { id: string; role: string; content: unknown[] };
type Reply = { turn_id: string; ids: string[] };

const reply = (id: string, path: string): Message => ({
  id,
  role: "assistant",
  content: [
    {
      type: "tool-call",
      toolCallId: `call-${id}`,
      toolName: "edit_file",
      args: { path, edits: [{ old_string: "a", new_string: "b" }] },
      result: { text: `Edited ./${path} (1 replacement)`, sessionId: "s" },
    },
  ],
});
const prompt = (id: string): Message => ({ id, role: "user", content: [] });
const change = (path: string, status: string) => ({
  path, status, added: 0, removed: 0, diff: status === "unchanged" ? "" : null, truncated: false,
});

function hooks() {
  const slots: { deps?: unknown[]; value?: unknown }[] = [];
  let at = 0;
  const changed = (deps: unknown[]) => {
    const slot = (slots[at++] ??= {});
    const same = slot.deps && deps.every((dep, index) => Object.is(dep, slot.deps?.[index]));
    slot.deps = deps;
    return { slot, stale: !same };
  };
  return {
    start: () => {
      at = 0;
    },
    useState: (init: unknown) => {
      const slot = (slots[at++] ??= { value: typeof init === "function" ? init() : init });
      return [slot.value, (next: (value: unknown) => unknown) => { slot.value = next(slot.value); }];
    },
    useMemo: (make: () => unknown, deps: unknown[]) => {
      const { slot, stale } = changed(deps);
      if (stale) slot.value = make();
      return slot.value;
    },
    useEffect: (run: () => unknown, deps: unknown[]) => {
      const { slot, stale } = changed(deps);
      if (!stale) return;
      (slot.value as (() => void) | undefined)?.();
      slot.value = run();
    },
  };
}

async function bridge(messages: Message[], answer: () => Promise<unknown>, renders: { messages?: Message[]; turns?: number }[] = [{}]) {
  const { start, ...react } = hooks();
  let turns = 0;
  let state = { files: [], latest: [], threadId: "" } as Record<string, unknown>;
  const asked: { reply: Reply; paths: string[] }[] = [];
  let unanswered = 0;
  const thread = { messages, isRunning: false };
  const pick = (read: (state: object) => unknown) => read({ thread, threadListItem: { remoteId: "t" } });
  const { EditsBridge } = loadWithStubs<{ EditsBridge: () => null }>(
    new URL("../src/features/chat/components/edits.tsx", import.meta.url),
    {
      react,
      "react/jsx-runtime": stubJsxRuntime(),
      "radix-ui": {},
      "@assistant-ui/react": { useAuiState: pick },
      "@hugeicons/core-free-icons": {},
      "@hugeicons/react": {},
      "@/components/assistant-ui/sandbox-files": { sandboxSessionIdFor: () => "s" },
      "@/components/ui/dropdown-menu": {},
      "@/components/ui/tooltip": {},
      "@/i18n": {},
      "@/lib/utils": {},
      "../api/chat-api": {
        getNetChanges: (_thread: string, files: { path: string }[], reply: Reply) => {
          asked.push({ reply, paths: files.map(({ path }) => path) });
          unanswered++;
          return answer().finally(() => unanswered--);
        },
      },
      "../hooks/use-chat-projects": { useChatProjects: () => ({ projects: [] }) },
      "../lib/chat-edits": chatEdits,
      "../lib/stable-list": stableList,
      "../runtime-provider": { useChatActive: () => true },
      "../stores/chat-edits-store": {
        useEditsStore: {
          getState: () => state,
          setState: (next: object) => {
            state = { ...state, ...next };
          },
        },
      },
      "../stores/chat-runtime-store": { useChatRuntimeStore: () => null },
      "./chat-file-icon": {},
      "./chat-files-menu": {
        useFilesProjectId: () => null,
        useFilesProjectTurns: () => turns,
        withCutOffNote: (read: unknown) => read,
      },
    },
  );
  for (const next of renders) {
    thread.messages = next.messages ?? messages;
    turns = next.turns ?? 0;
    start();
    EditsBridge();
  }
  // A waiting comparison starts in the same turn as the answer before it, so a fixed wait is not needed.
  do await new Promise((resolve) => setTimeout(resolve, 1));
  while (unanswered > 0);
  const shown = (list: unknown) =>
    (list as chatEdits.EditedFile[]).map((file) => [file.path, file.net?.status ?? "listed", file.edits.length]);
  return { asked, files: shown(state.files), latest: shown(state.latest) };
}

test("the latest reply is the last that edited a file, compared like the whole chat", async () => {
  const messages = [prompt("u1"), reply("a1", "a.py"), prompt("u2"), reply("a2", "a.py"), prompt("u3"), { ...prompt("a3"), role: "assistant" }];
  const { asked, files, latest } = await bridge(messages, async () => ({
    files: [change("a.py", "unchanged")],
    latest: [change("a.py", "modified")],
  }));
  assert.deepEqual(asked, [{ reply: { turn_id: "u2", ids: ["a2"] }, paths: ["a.py"] }]);
  assert.deepEqual(files, [["a.py", "unchanged", 2]]);
  assert.deepEqual(latest, [["a.py", "modified", 1]]);
});

test("a file with no answer for the reply alone lists the edits shown, also when the reply goes on in another message", async () => {
  const messages = [prompt("u1"), reply("a1", "a.py"), prompt("u2"), { ...prompt("a2"), role: "assistant" }, reply("a3", "b.py")];
  const { asked, files, latest } = await bridge(messages, async () => ({ files: [change("b.py", "modified")], latest: [] }));
  assert.deepEqual(asked[0]?.reply, { turn_id: "u2", ids: ["a2", "a3"] });
  assert.deepEqual(files, [["b.py", "modified", 1], ["a.py", "listed", 1]]);
  assert.deepEqual(latest, [["b.py", "listed", 1]]);
});

test("without an answer both views list the edits", async () => {
  const messages = [prompt("u1"), reply("a1", "a.py")];
  const { files, latest } = await bridge(messages, () => Promise.reject(new Error("offline")));
  assert.deepEqual([files, latest], [[["a.py", "listed", 1]], [["a.py", "listed", 1]]]);
});

test("while one comparison runs, only the newest of the later ones is asked for after it", async () => {
  let running = 0;
  let most = 0;
  const answers = ["unchanged", "modified"];
  const { asked, files } = await bridge(
    [prompt("u1"), reply("a1", "a.py")],
    async () => {
      most = Math.max(most, ++running);
      await new Promise((resolve) => setTimeout(resolve, 2));
      running--;
      return { files: [change("a.py", answers.shift() ?? "too many")], latest: [] };
    },
    [1, 2, 3, 4, 5].map((turns) => ({ turns })),
  );
  assert.deepEqual([asked.length, most], [2, 1]);
  assert.deepEqual(files, [["a.py", "modified", 1]]);
});

test("a later message of the reply made again is compared again, and nothing else is", async () => {
  const more = (id: string): Message => ({ id, role: "assistant", content: [] });
  const before = [prompt("u1"), reply("a1", "a.py")];
  const { asked } = await bridge([], async () => ({ files: [], latest: [] }), [
    { messages: [...before, more("a2")] },
    { messages: [...before, more("a2")] },
  ]);
  assert.deepEqual(asked.map(({ reply }) => reply.ids), [["a1", "a2"]]);
  const again = await bridge([], async () => ({ files: [], latest: [] }), [
    { messages: [...before, more("a2")] },
    { messages: [...before, more("a3")] },
  ]);
  assert.deepEqual(again.asked.map(({ reply }) => reply.ids).at(-1), ["a1", "a3"]);
});

test("the side panel reads its files again after a reply, an upload, a background task or a return to Studio, also outside a project", () => {
  const { start, ...react } = hooks();
  const sandboxUploadListeners = new Set<() => void>();
  let read = 0;
  let isRunning = false;
  let tasks: { id: string; state: string }[] = [];
  globalThis.window = new EventTarget() as unknown as Window & typeof globalThis;
  const known: Record<string, unknown> = {
    react: { ...react, lazy: () => null, memo: (part: unknown) => part, createContext: () => null },
    zustand: { create: () => () => null },
    "@assistant-ui/react": { useAuiState: (pick: (state: object) => unknown) => pick({ thread: { isRunning } }) },
    "@/components/assistant-ui/math-block-containment": { engineFindsSkippedContent: () => true },
    "@/components/assistant-ui/sandbox-upload": { sandboxUploadListeners },
    "../chat-project-scope": { useChatProjectScope: () => null },
    "../stores/files-project-store": { useFilesProject: { setState: () => {} }, rereadProject: () => read++ },
    "./task-controls": { useChatTasks: () => tasks },
  };
  const { FilesProjectBridge } = loadWithStubs<{ FilesProjectBridge: () => null }>(
    new URL("../src/features/chat/components/chat-files-menu.tsx", import.meta.url),
    new Proxy(known, { has: () => true, get: (stubs, name: string) => stubs[name] ?? {} }),
  );
  const reads = (act: () => void) => {
    const before = read;
    act();
    start();
    FilesProjectBridge();
    return read - before;
  };
  assert.equal(reads(() => {}), 0);
  assert.equal(reads(() => window.dispatchEvent(new Event("focus"))), 1);
  assert.equal(reads(() => sandboxUploadListeners.forEach((listener) => listener())), 1);
  assert.equal(reads(() => { isRunning = true; tasks = [{ id: "t1", state: "running" }]; }), 0);
  assert.equal(reads(() => { isRunning = false; }), 1);
  assert.equal(reads(() => { tasks = [{ id: "t1", state: "finished" }]; }), 1);
});
