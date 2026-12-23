// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import ts from "@typescript/typescript6";

import { isQueryDraftId } from "../src/features/chat/utils/composer-draft.ts";
import * as draftPick from "../src/features/chat/utils/draft-project-pick.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const provider = readSrc("features/chat/runtime-provider.tsx");
const from = provider.indexOf("function ThreadNewChatSwitch({");
const switchSource = provider.slice(from, provider.indexOf("\n}\n", from) + 2);

type Search = { new?: string; project?: string; thread?: string };

function chat(search: Search) {
  let files = 2;
  let hasMessages = false;
  let landings = 0;
  const run = (effect: () => void) => effect();
  const store = Object.assign(() => undefined, {
    getState: () => ({
      activeThreadId: "local",
      setActiveThreadId() {},
      setActiveProjectId() {},
      resetDraftChatSettings() {},
    }),
  });
  const threads = { isLoading: false, mainThreadId: "local" };
  const aui = {
    composer: () => ({ clearAttachments: async () => void (files = 0) }),
    threads: () => ({ switchToNewThread: async () => undefined }),
  };
  const Switch = new Function(
    "useAui",
    "useAuiState",
    "useChatRuntimeStore",
    "useEffect",
    "requestTemporaryPromptQueueStop",
    "isChatThreadDeleted",
    "takeCarriedDraft",
    "takeServerForNewChat",
    "openTemporaryCharacterChat",
    `${ts.transpileModule(switchSource, { compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX } }).outputText}; return ThreadNewChatSwitch;`,
  )(
    () => aui,
    (select: (state: object) => unknown) => select({ threads }),
    store,
    run,
    () => {},
    () => false,
    draftPick.takeCarriedDraft,
    () => null,
    async () => {},
  );
  const state = {
    current: {
      activeNonce: search.new ?? null,
      hasSwitched: true,
      attempt: 1,
      draftAttempt: 1,
      pendingSavedThreadIds: [],
      nonceThread: null,
      landedAttempt: 1,
    },
  };
  const render = async (nonce: string, projectId?: string) => {
    Switch({ nonce, projectId, paused: false, newThreadSwitchStateRef: state });
    await new Promise((resolve) => setImmediate(resolve));
  };
  // ProjectLanding mounts on the page's old nonce, then replaces it.
  const open = async (next: Search) => {
    search = next;
    if (next.new) return render(next.new, next.project);
    landings += 1;
    await render(`old-${landings}`, next.project);
    draftPick.settleCarriedDraft(next.project!, `new-${landings}`);
    await render(`new-${landings}`, next.project);
  };
  const { useStartInProject } = loadWithStubs<{
    useStartInProject: () => (id: string) => Promise<void>;
  }>(new URL("../src/features/chat/components/folder-chooser.tsx", import.meta.url), {
    ...Object.fromEntries(
      `@/components/ui/button @/i18n @/i18n/en/surfaces @/lib/folder-icons @/lib/navigation-nonce @hugeicons/react
      ../api/chat-api ../hooks/use-chat-projects ../lib/folder-path ../stores/active-chat-menu-store
      ./working-folder-picker react/jsx-runtime`.split(/\s+/).map((name) => [name, {}]),
    ),
    "./chat-summary": { chatHasMessages: () => hasMessages },
    "../stores/chat-runtime-store": { useChatRuntimeStore: store },
    "../utils/composer-draft": { isQueryDraftId },
    "../utils/draft-project-pick": draftPick,
    "@tanstack/react-router": {
      useNavigate: () => (to: { search: (from: Search) => Search }) => open(to.search(search)),
    },
  });
  const start = useStartInProject();
  return {
    pick: async (project: string) => {
      const query = new URLSearchParams(search as Record<string, string>);
      Object.assign(globalThis, { window: { location: { search: `?${query}` } } });
      await start(project);
    },
    open,
    files: () => files,
    search: () => search,
    attach: () => void (files = 2),
    send: () => void (hasMessages = true),
  };
}

test("files attached to an unsent chat stay when a project is picked for it", async () => {
  for (const unsent of [{ new: "draft" }, {}, { new: "draft", project: "p0" }]) {
    const c = chat(unsent);
    await c.pick("p1");
    assert.equal(c.files(), 2, JSON.stringify(unsent));
    await c.pick("p2");
    assert.equal(c.files(), 2, "and again when the pick changes");
  }
});

test("opening another chat or project still leaves the files behind", async () => {
  for (const next of [{ new: "other" }, { new: "other", project: "p1" }, { project: "p1" }, { project: "p2" }]) {
    const c = chat({ new: "draft" });
    await c.pick("p1");
    await c.open(next);
    assert.equal(c.files(), 0, JSON.stringify(next));
  }
});

test("a project picked for a link's chat does not keep its files for a later new chat", async () => {
  for (const next of [{ new: "other", project: "p1" }, { project: "p1" }]) {
    const c = chat({ new: "query-1" });
    await c.pick("p1");
    assert.equal(c.files(), 2);
    await c.open(next);
    assert.equal(c.files(), 0, JSON.stringify(next));
  }
});

test("a pick that changes nothing is not saved for the next visit", async () => {
  const c = chat({ project: "p1" });
  await c.pick("p1");
  c.attach();
  await c.open({ project: "p1" });
  assert.equal(c.files(), 0);
});

test("a project picked from a chat with messages starts clean", async () => {
  const sent = chat({ new: "draft" });
  sent.send();
  await sent.pick("p1");
  assert.equal(sent.files(), 0);
  // A temporary chat opened by a link keeps the link's nonce after it is sent.
  const linked = chat({ new: "query-1" });
  linked.send();
  await linked.pick("p1");
  assert.deepEqual(linked.search(), { project: "p1" });
  assert.equal(linked.files(), 0);
  const saved = chat({ thread: "t1" });
  await saved.pick("p1");
  assert.equal(saved.files(), 0);
});
