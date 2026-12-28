// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as chatEdits from "../src/features/chat/lib/chat-edits.ts";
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

async function bridge(messages: Message[], answer: () => Promise<unknown>, renders = 1) {
  let cleanups: ((() => void) | void)[] = [];
  let state = { files: [], latest: [], threadId: "" } as Record<string, unknown>;
  const asked: { reply: Reply; paths: string[] }[] = [];
  const thread = { messages, isRunning: false };
  const pick = (read: (state: object) => unknown) => read({ thread, threadListItem: { remoteId: "t" } });
  const { EditsBridge } = loadWithStubs<{ EditsBridge: () => null }>(
    new URL("../src/features/chat/components/edits.tsx", import.meta.url),
    {
      react: { useEffect: (run: () => (() => void) | void) => void cleanups.push(run()), useState: (init: () => unknown) => [init()] },
      "react/jsx-runtime": stubJsxRuntime(),
      "radix-ui": {},
      "@assistant-ui/react": { useAui: () => ({ thread: () => ({ getState: () => thread }) }), useAuiState: pick },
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
          return answer();
        },
      },
      "../hooks/use-chat-projects": { useChatProjects: () => ({ projects: [] }) },
      "../lib/chat-edits": chatEdits,
      "../lib/stable-list": { stableList: () => (list: unknown) => list },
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
        useFilesProjectTurns: () => 0,
        withCutOffNote: (read: unknown) => read,
      },
    },
  );
  for (let render = 0; render < renders; render++) {
    const last = cleanups;
    cleanups = [];
    for (const cleanup of last) cleanup?.();
    EditsBridge();
  }
  await new Promise((resolve) => setTimeout(resolve, 20));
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
    5,
  );
  assert.deepEqual([asked.length, most], [2, 1]);
  assert.deepEqual(files, [["a.py", "modified", 1]]);
});
