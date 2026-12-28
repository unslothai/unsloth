// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import ts from "@typescript/typescript6";

import * as chatUploads from "../src/features/chat/utils/chat-uploads.ts";
import { NEW_CHAT_DRAFT_ID, composerDraftKey, isQueryDraftId } from "../src/features/chat/utils/composer-draft.ts";
import * as draftPick from "../src/features/chat/utils/draft-project-pick.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

const provider = readSrc("features/chat/runtime-provider.tsx");
const from = provider.indexOf("function ThreadNewChatSwitch({");
const switchSource = provider.slice(from, provider.indexOf("\n}\n", from) + 2);

type Search = { new?: string; project?: string; thread?: string };

function chat(search: Search, detached = false, splitId?: string) {
  let files = 2;
  let hasMessages = false;
  let savedId: string | null = null;
  let landings = 0;
  const projects: string[] = [];
  let request = async (_to: string) => {};
  let folder = async () => {};
  let filesMoved = 0;
  let activeProject: string | null = null;
  let incognito = false;
  let sent = false;
  let reopened = false;
  let chatActive = true;
  let draftEpoch = 0;
  let saved: readonly unknown[] = ["kept"];
  let chooseFolder: (selection: object) => Promise<void>;
  const run = (effect: () => void) => effect();
  const store = Object.assign(() => undefined, {
    getState: () => ({
      activeThreadId: "local",
      incognito,
      draftEpoch,
      giveUpDraft: () => void (draftEpoch += 1),
      setActiveThreadId() {},
      setActiveProjectId: (id: string | null) => void (activeProject = id),
      resetDraftChatSettings() {},
    }),
  });
  const threads = { isLoading: false, mainThreadId: "local" };
  const aui = {
    composer: () => ({ clearAttachments: async () => void (files = 0) }),
    threads: () => ({
      getState: () => threads,
      switchToNewThread: async () => undefined,
      switchToThread: async () => undefined,
      __internal_getAssistantRuntime: () => ({ threads: { getItemById: () => ({ getState: () => ({ remoteId: reopened ? "local" : undefined }) }) } }),
    }),
    threadListItem: () => ({ getState: () => ({ remoteId: sent ? "local" : undefined }) }),
  };
  const Switch = new Function(
    "useAui",
    "useAuiState",
    "useChatRuntimeStore",
    "useEffect",
    "useChatActive",
    "requestTemporaryPromptQueueStop",
    "endTemporaryChat",
    "isChatThreadDeleted",
    "takeCarriedDraft",
    "isCarriedDraftChat",
    "isQueryDraftId",
    "awaitsTemporaryCharacterChat",
    "NEW_CHAT_DRAFT_ID",
    "composerDraftKey",
    "keepDraftFiles",
    "openTemporaryCharacterChat",
    "MAX_PENDING_SAVED_THREAD_SWITCHES",
    `${ts.transpileModule(switchSource, { compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX } }).outputText}; return ThreadNewChatSwitch;`,
  )(
    () => aui,
    (select: (state: object) => unknown) => select({ threads }),
    store,
    run,
    () => chatActive,
    () => {},
    () => {},
    () => false,
    draftPick.takeCarriedDraft,
    draftPick.isCarriedDraftChat,
    isQueryDraftId,
    (nonce: string) => nonce === "character",
    NEW_CHAT_DRAFT_ID,
    composerDraftKey,
    async (key: string, files: readonly unknown[]) => {
      assert.equal(key, composerDraftKey(NEW_CHAT_DRAFT_ID));
      saved = files;
    },
    async () => {},
    16,
  );
  const state = {
    current: {
      activeNonce: search.new ?? null,
      hasSwitched: true,
      attempt: 1,
      draftAttempt: 1,
      plainDraft: isQueryDraftId(search.new) ? null : 0,
      draftProject: search.project,
      pendingSavedThreadIds: [],
      nonceThread: null,
      landedAttempt: 1,
    },
  };
  const render = async (nonce: string, projectId?: string) => {
    Switch({ nonce, projectId, paused: false, newThreadSwitchStateRef: state });
    await new Promise((resolve) => setImmediate(resolve));
  };
  const open = async (next: Search) => {
    search = next;
    if (next.thread) return;
    if (next.new) return render(next.new, next.project);
    landings += 1;
    const mounted = render(`old-${landings}`, next.project);
    draftPick.settleCarriedDraft(next.project!, `new-${landings}`);
    await Promise.all([mounted, render(`new-${landings}`, next.project)]);
  };
  const { useStartInProject, ChooseFolder } = loadWithStubs<{
    useStartInProject: () => (id: string, chat?: undefined, onUnsentMoved?: () => void) => Promise<void>;
    ChooseFolder: (props: { onChosen: () => void }) => unknown;
  }>(new URL("../src/features/chat/components/folder-chooser.tsx", import.meta.url), {
    ...Object.fromEntries(
      `@/components/ui/button @/i18n/en/surfaces @/lib/folder-icons @hugeicons/react
      ../api/chat-api ../lib/folder-path`.split(/\s+/).map((name) => [name, {}]),
    ),
    "@/i18n": { useT: () => String, translate: String },
    "@/lib/toast": { toast: { error() {} } },
    "@/lib/navigation-nonce": { createNavigationNonce: () => "minted" },
    "react/jsx-runtime": stubJsxRuntime(),
    "../hooks/use-chat-projects": {
      createChatProject: async () => {
        await folder();
        return { id: "folder" };
      },
      moveChatItemToProject: async ({ id }: { id: string }, to: string) => {
        await request(to);
        projects.push(`${id}>${to}`);
      },
    },
    "../runtime-provider": { useInDetachedChat: () => detached },
    "../stores/chat-split-store": { useChatSplitStore: { getState: () => ({ split: splitId ? { threadId: splitId } : null }) } },
    "../stores/active-chat-menu-store": {
      useActiveChatMenuStore: Object.assign(() => false, { getState: () => ({ menu: null }) }),
    },
    "./working-folder-picker": {
      useCanChooseFolder: () => true,
      useFolderChoice: ({ onChange }: { onChange: typeof chooseFolder }) => {
        chooseFolder = onChange;
        return {};
      },
    },
    "./chat-summary": {
      chatHasMessages: () => hasMessages,
      useChatHasMessages: () => hasMessages,
      shownChatId: () => savedId,
      savedUnsentChatId: () => (hasMessages ? null : savedId),
    },
    "../stores/chat-runtime-store": { useChatRuntimeStore: store },
    "../utils/chat-uploads": chatUploads,
    "../utils/composer-draft": { isQueryDraftId },
    "../utils/draft-project-pick": draftPick,
    "@tanstack/react-router": {
      useNavigate: () => (to: { search: Search | ((from: Search) => Search) }) =>
        open(typeof to.search === "function" ? to.search(search) : to.search),
    },
  });
  const start = useStartInProject();
  ChooseFolder({ onChosen() {} });
  const locate = () => {
    const query = new URLSearchParams(search as Record<string, string>);
    Object.assign(globalThis, { window: { location: { search: `?${query}` } } });
  };
  return {
    pick: async (project: string) => {
      locate();
      await start(project, undefined, () => void (filesMoved += 1));
    },
    chooseFolder: async () => {
      locate();
      await chooseFolder({ token: "lease", displayName: "docs" });
    },
    open,
    reopen: async (next: Search) => {
      reopened = true;
      await open(next);
      reopened = false;
    },
    files: () => files,
    filesMoved: () => filesMoved,
    search: () => search,
    attach: () => void (files = 2),
    temporary: (next: boolean) => void (incognito = next),
    endTemporary: async ({ away = false, wasSent = false } = {}) => {
      incognito = false;
      sent = wasSent;
      chatActive = !away;
      Switch({ nonce: search.new, projectId: search.project, paused: away, newThreadSwitchStateRef: state });
      if (!sent) files = saved.length;
      sent = false;
      chatActive = true;
    },
    epoch: () => draftEpoch,
    saved: () => saved.length,
    save: () => void (saved = ["kept"]),
    leave: () => void Object.assign(state.current, { activeNonce: null, savedShown: true }),
    addDocument: (id = "saved") => void (savedId = id),
    // Another chat on screen, or the same one at a new address.
    show: (next: Search, id: string | null) => {
      search = next;
      savedId = id;
      locate();
    },
    activeProject: () => activeProject,
    onFolder: (next: typeof folder) => void (folder = next),
    projects,
    onMove: (next: typeof request) => void (request = next),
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

test("files attached to an unsent New chat stay when New chat is opened again", async () => {
  const c = chat({ new: "draft" });
  await c.open({ new: "first" });
  c.attach();
  for (const nonce of ["second", "third"]) {
    await c.open({ new: nonce });
    assert.equal(c.files(), 2);
  }
});

test("unsent files stay out of projects, links and temporary chats, and theirs out of a New chat", async () => {
  for (const [other, temporary] of [
    [{ new: "p", project: "p1" }, false],
    [{ project: "p1" }, false],
    [{ new: "query-1" }, false],
    [{ new: "secret" }, true],
    [{ new: "character" }, false],
  ] satisfies [Search, boolean][]) {
    const c = chat({ new: "draft" });
    await c.open({ new: "first" });
    c.attach();
    c.temporary(temporary);
    await c.open(other);
    assert.equal(c.files(), 0, `into ${JSON.stringify(other)}`);
    c.attach();
    c.temporary(false);
    await c.open({ new: "last" });
    assert.equal(c.files(), 0, `out of ${JSON.stringify(other)}`);
  }
});

test("a chat that becomes temporary or a project's in place keeps its files to itself", async () => {
  const temporary = chat({ new: "draft" });
  await temporary.open({ new: "first" });
  temporary.temporary(true);
  await temporary.open({ new: "first" });
  temporary.attach();
  temporary.temporary(false);
  await temporary.open({ new: "second" });
  assert.equal(temporary.files(), 0);
  const project = chat({ new: "draft" });
  await project.open({ new: "first" });
  await project.open({ new: "first", project: "p1" });
  project.attach();
  await project.open({ new: "second" });
  assert.equal(project.files(), 0);
  await project.open({ new: "second", project: "p1" });
  await project.open({ new: "second" });
  project.attach();
  await project.open({ new: "third" });
  assert.equal(project.files(), 2, "out of the project again");
});

test("the saved copy comes back only in the kind of chat it was made in", async () => {
  // N New chat, A and B projects, T a temporary chat, S a saved chat.
  for (const [way, kept] of [["NTN", 1], ["NSN", 1], ["NTB", 0], ["NSB", 0], ["NNTB", 0], ["BTB", 1], ["BSB", 1], ["BSA", 0], ["BTN", 0], ["BSN", 0]] as const) {
    const c = chat({ new: "draft" });
    for (const [at, to] of [..."N", ...way].entries()) {
      c.temporary(to === "T");
      if (to === "S") c.leave();
      else await c.open({ new: `${way}-${at}`, ...(to === "A" || to === "B" ? { project: to } : {}) });
      if (at === 1) c.save();
    }
    assert.equal(c.saved(), kept, way);
  }
  const picked = chat({ new: "draft" });
  await picked.pick("p1");
  assert.equal(picked.saved(), 1, "a project picked for the draft takes them along");
});

test("a folder chosen for an unsent chat takes the saved copy along", async () => {
  for (const [next, kept] of [[{ project: "folder" }, 1], [{ new: "other" }, 0], [{ project: "p2" }, 0]] satisfies [Search, number][]) {
    const c = chat({ new: "draft" });
    await c.open({ new: "first" });
    await c.chooseFolder();
    assert.deepEqual(c.search(), { new: "first", project: "folder" });
    c.leave();
    await c.open(next);
    assert.equal(c.saved(), kept, JSON.stringify(next));
  }
});

test("the files a temporary chat gives back stay when New chat is opened, unless they are a project's", async () => {
  for (const [from, kept] of [[{ new: "first" }, 1], [{ new: "first", project: "p1" }, 0]] satisfies [Search, number][]) {
    for (const away of [false, true]) {
      const c = chat({ new: "draft" });
      await c.open(from);
      c.save();
      c.temporary(true);
      await c.open({ new: "secret" });
      await c.endTemporary({ away });
      if (!away) assert.equal(c.files(), kept, JSON.stringify(from));
      for (const nonce of ["second", "third"]) {
        await c.open({ new: nonce });
        assert.deepEqual([c.files(), c.saved()], [kept, kept]);
      }
    }
  }
});

test("a project's files wait for it while another page is over the temporary chat", async () => {
  const c = chat({ new: "draft" });
  await c.open({ project: "p1" });
  c.save();
  c.temporary(true);
  await c.open({ new: "secret" });
  await c.endTemporary({ away: true });
  await c.open({ project: "p1" });
  assert.deepEqual([c.files(), c.saved()], [1, 1]);
});

test("saving a temporary chat to history leaves the draft behind it alone", async () => {
  for (const [from, next, kept] of [
    [{ project: "p1" }, { project: "p1" }, 1],
    [{ project: "p1" }, { new: "other" }, 0],
    [{ new: "first" }, { new: "other" }, 1],
    [{ new: "first" }, { project: "p1" }, 0],
  ] satisfies [Search, Search, number][]) {
    for (const opened of [true, false]) {
      const c = chat({ new: "draft" });
      await c.open(from);
      c.save();
      c.temporary(true);
      await c.open({ new: "secret" });
      const before = c.epoch();
      await c.endTemporary({ wasSent: true });
      assert.deepEqual([c.saved(), c.epoch()], [1, before], "it is still the same chat");
      if (opened) c.leave();
      await c.open(next);
      assert.equal(c.saved(), kept, `${JSON.stringify(from)} to ${JSON.stringify(next)}`);
    }
  }
});

test("a sent chat opened again with Back keeps its next message's file and leaves the draft that waits alone", async () => {
  for (const [from, next, kept] of [
    [{ project: "p1" }, { project: "p1" }, 1],
    [{ project: "p1" }, { new: "other" }, 0],
    [{ new: "first" }, { new: "other" }, 1],
    [{ new: "first" }, { project: "p1" }, 0],
  ] satisfies [Search, Search, number][]) {
    const c = chat({ new: "draft" });
    await c.open(from);
    c.save();
    c.temporary(true);
    await c.open({ new: "secret" });
    c.leave();
    c.temporary(false);
    c.attach();
    await c.reopen({ new: "secret" });
    assert.deepEqual([c.files(), c.saved()], [2, 1], JSON.stringify(from));
    const opening = c.open(next);
    assert.equal(c.files(), 2, "its message box is still on screen");
    await opening;
    assert.equal(c.saved(), kept, `${JSON.stringify(from)} to ${JSON.stringify(next)}`);
  }
});

test("Temporary turned on and off in a chat whose folder was chosen gives its files back", async () => {
  const c = chat({ new: "draft" });
  await c.open({ new: "first", project: "p1" });
  c.save();
  c.temporary(true);
  draftPick.carryDraftToNewChat("first");
  await c.open({ new: "first" });
  await c.endTemporary();
  assert.equal(c.saved(), 1);
  await c.open({ new: "second" });
  assert.deepEqual([c.files(), c.saved()], [1, 1], "it is in no project now, so New chat keeps them");
});

test("a draft is given up with its files, and only then", async () => {
  const c = chat({ new: "draft" });
  await c.open({ new: "first" });
  const before = c.epoch();
  await c.open({ new: "second" });
  assert.equal(c.epoch(), before);
  await c.open({ new: "query-1" });
  assert.equal(c.epoch(), before + 1);
  await c.pick("p1");
  assert.equal(c.epoch(), before + 1, "a project picked for it keeps it");
});

test("a look at a saved chat gives up no draft that comes back", async () => {
  for (const [from, to, given] of [
    [{ new: "first" }, { new: "other" }, 0],
    [{ project: "p1" }, { project: "p1" }, 0],
    [{ new: "first" }, { project: "p1" }, 1],
    [{ project: "p1" }, { new: "other" }, 1],
    [{ new: "query-1" }, { new: "other" }, 1],
  ] satisfies [Search, Search, number][]) {
    const c = chat({ new: "draft" });
    await c.open(from);
    const before = c.epoch();
    c.leave();
    await c.open(to);
    assert.equal(c.epoch() > before, given === 1, `${JSON.stringify(from)} to ${JSON.stringify(to)}`);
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

test("moving a saved split draft does not change the main project or address", async () => {
  for (const route of [{ thread: "main" }, { new: "draft" }, { project: "main" }]) {
    const c = chat(route, false, "saved");
    c.addDocument();
    await c.pick("p1");
    assert.deepEqual(c.projects, ["saved>p1"]);
    assert.deepEqual(c.search(), route);
    assert.equal(c.activeProject(), null);
  }
});

test("a chat saved for its documents moves to the picked project and stays open", async () => {
  for (const [unsent, opened] of [
    [{ new: "draft" }, { new: "draft", project: "p1" }],
    [{ new: "draft", project: "p0" }, { new: "draft", project: "p1" }],
    [{ new: "query-1" }, { new: "query-1", project: "p1" }],
    [{ project: "p0" }, { thread: "saved", project: "p1" }],
    // The page follows the project of a chat it shows by its id.
    [{}, {}],
    [{ thread: "saved" }, { thread: "saved" }],
  ] satisfies [Search, Search][]) {
    const c = chat(unsent);
    c.addDocument();
    await c.pick("p1");
    assert.deepEqual(c.search(), opened, JSON.stringify(unsent));
    assert.deepEqual(c.projects, ["saved>p1"]);
    assert.equal(c.files(), 2);
    await c.pick("p2");
    assert.deepEqual(c.projects, ["saved>p1", "saved>p2"]);
  }
});

test("Choose folder in the Files panel moves a chat saved for its documents", async () => {
  const c = chat({ new: "draft" });
  c.addDocument();
  await c.chooseFolder();
  assert.deepEqual(c.projects, ["saved>folder"]);
  assert.deepEqual(c.search(), { new: "draft", project: "folder" });
});

test("a chat with documents and messages is left where it is", async () => {
  const c = chat({ thread: "saved" });
  c.addDocument();
  c.send();
  await c.pick("p1");
  assert.deepEqual(c.projects, []);
  assert.deepEqual(c.search(), { project: "p1" });
});

test("a pick waits for the files it would drop", async () => {
  const pick = async (unsent: Search, uploads: "uploading" | "queued") => {
    const c = chat(unsent);
    c.addDocument();
    chatUploads.setChatUploads("saved", uploads);
    const picked = c.pick("p1");
    await new Promise((resolve) => setImmediate(resolve));
    const early = [...c.projects];
    chatUploads.setChatUploads("saved", null);
    await picked;
    assert.deepEqual(c.projects, ["saved>p1"]);
    return early;
  };
  assert.deepEqual(await pick({ new: "draft" }, "uploading"), ["saved>p1"]);
  assert.deepEqual(await pick({ new: "draft" }, "queued"), []);
  assert.deepEqual(await pick({ project: "p0" }, "uploading"), []);
});

test("a project picked in a side chat leaves the main chat's documents where they are", async () => {
  const c = chat({ thread: "saved" }, true);
  c.addDocument();
  await c.pick("p1");
  assert.deepEqual(c.projects, []);
  assert.deepEqual(c.search(), { project: "p1" });
});

test("the last of two quick picks wins, whichever answers first", async () => {
  const tick = () => new Promise((resolve) => setImmediate(resolve));
  for (const [unsent, refused, opened] of [
    [{ new: "draft" }, null, { new: "draft", project: "p2" }],
    [{ project: "p0" }, null, { thread: "saved", project: "p2" }],
    [{ new: "draft" }, "p1", { new: "draft", project: "p2" }],
    [{ new: "draft" }, "p2", { new: "draft", project: "p1" }],
  ] satisfies [Search, string | null, Search][]) {
    const c = chat(unsent);
    c.addDocument();
    let answerFirst = () => {};
    c.onMove(async (to) => {
      if (to === "p1") await new Promise<void>((resolve) => (answerFirst = resolve));
      if (to === refused) throw new Error("refused");
    });
    const first = c.pick("p1");
    await tick();
    const second = c.pick("p2");
    await tick();
    answerFirst();
    await Promise.all([first, second]);
    assert.deepEqual(c.search(), opened, `${JSON.stringify(unsent)} refused ${refused}`);
    assert.deepEqual(c.projects, ["saved>p1", "saved>p2"].filter((move) => move !== `saved>${refused}`));
  }
});

test("a slow folder pick moves the chat it was made in, or nothing", async () => {
  for (const [saved, meanwhile, moved] of [
    ["saved", (c) => c.show({ new: "other" }, "other"), []],
    [null, (c) => c.show({ new: "other" }, "other"), []],
    [null, (c) => c.addDocument(), ["saved>folder"]],
    ["saved", (c) => c.send(), ["saved>folder"]],
  ] satisfies [string | null, (c: ReturnType<typeof chat>) => void, string[]][]) {
    const c = chat({ new: "draft" });
    if (saved) c.addDocument(saved);
    c.onFolder(async () => meanwhile(c));
    await c.chooseFolder();
    assert.deepEqual(c.projects, moved);
    assert.deepEqual(c.search(), moved.length ? { new: "draft", project: "folder" } : { new: "other" });
  }
});

test("a chat sent while it moves shows its new project", async () => {
  for (const [unsent, sent, opened] of [
    [{ thread: "saved" }, { thread: "saved" }, { thread: "saved" }],
    [{ new: "draft" }, { thread: "saved" }, { thread: "saved" }],
    [{ new: "draft" }, { new: "draft" }, { new: "draft", project: "p1" }],
    [{ project: "p0" }, { project: "p0" }, { thread: "saved", project: "p1" }],
  ] satisfies [Search, Search, Search][]) {
    const c = chat(unsent);
    c.addDocument();
    c.onMove(async () => {
      c.send();
      c.show(sent, "saved");
    });
    await c.pick("p1");
    assert.equal(c.activeProject(), "p1", JSON.stringify(unsent));
    assert.deepEqual(c.search(), opened);
  }
});

test("a chat left while it moves does not change the project on screen", async () => {
  const c = chat({ new: "draft" });
  c.addDocument();
  c.onMove(async () => c.show({ new: "other" }, "other"));
  await c.pick("p1");
  assert.equal(c.activeProject(), null);
  assert.deepEqual(c.search(), { new: "other" });
});

test("files are told of a move only when their unsent chat made it", async () => {
  for (const [unsent, saved, change, moved] of [
    [{ new: "draft" }, false, () => {}, 1],
    [{ new: "query-1" }, false, () => {}, 1],
    [{ project: "p1" }, false, () => {}, 0],
    [{ new: "draft" }, false, (c) => c.send(), 0],
    [{ new: "draft" }, true, () => {}, 1],
    [{ new: "draft" }, true, (c) => c.onMove(async () => Promise.reject(new Error("refused"))), 0],
  ] satisfies [Search, boolean, (c: ReturnType<typeof chat>) => void, number][]) {
    const c = chat(unsent);
    if (saved) c.addDocument();
    change(c);
    await c.pick("p1");
    assert.equal(c.filesMoved(), moved, JSON.stringify([unsent, saved]));
  }
});
