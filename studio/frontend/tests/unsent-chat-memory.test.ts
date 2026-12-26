// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { register, registerHooks } from "node:module";
import test from "node:test";

import { open, react } from "./helpers/component-view.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

register("./store-settings-resolver.mjs", import.meta.url);

const CHAT = new URL("../src/features/chat/", import.meta.url);
const HOOK = new URL("hooks/use-draft-memory-off.ts", CHAT);
const composer = readSrc("components/assistant-ui/thread.tsx");
const callsIn = (source: string) => (source.match(/^  use(\w*)DraftMemoryOff\([\s\S]*?\);$/gm) ?? []).join("\n");
const calls = callsIn(composer);
const compareCalls = callsIn(readSrc("features/chat/shared-composer.tsx"));
const between = (from: string, to: string) => composer.slice(composer.indexOf(from), composer.indexOf(to, composer.indexOf(from)));
const failedSend = ts.transpileModule(
  `return (${between("  const captureUnsent = useCallback(", "  }, [aui, composerIdentity, restoreDraftFiles").slice("  const captureUnsent = useCallback(".length)}  })();`,
  { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
).outputText;
const later = setTimeout;

type Drafts = typeof import("../src/features/chat/utils/composer-draft.ts");
type Store = typeof import("../src/features/chat/stores/chat-runtime-store.ts");
type Waiting = { text?: string; paste?: string; file?: string };

let tabs = 0;
let savedFiles: File[];
let reading: Promise<void> | undefined;

/** One browser tab with the message box of the chat it shows. A reload is another tab. */
async function openTab({ share = false, coldFiles = false, ...start }: { link?: string; thread?: string; comparing?: boolean; share?: boolean; coldFiles?: boolean } = {}) {
  const tab = ++tabs;
  const drafts = coldFiles
    ? loadWithStubs<Drafts>(new URL("utils/composer-draft.ts", CHAT), {
        "./draft-files.ts": { ...await import("../src/features/chat/utils/draft-files.ts"), draftFiles: async () => (await reading, savedFiles) },
      })
    : (await import(`${CHAT}utils/composer-draft.ts?tab=${tab}`)) as Drafts;
  const { useChatRuntimeStore: chat } = (await import(`${CHAT}stores/chat-runtime-store.ts?tab=${tab}`)) as Store;
  const hooks = existsSync(HOOK)
    ? loadWithStubs<Record<string, unknown>>(HOOK, {
        react,
        "../stores/chat-runtime-store": { useChatRuntimeStore: Object.assign((select: (state: object) => unknown) => select(chat.getState()), chat) },
        "../utils/composer-draft": drafts,
        "../utils/draft-files": { draftFiles: async () => (await reading, savedFiles) },
      })
    : {};
  const box = { incognito: false, threadListItemRemoteId: undefined as string | undefined, draftThreadId: "", composerText: "", composerAttachmentSignature: "", composerHasFiles: false };
  // A link's chat keeps its own draft.
  const shares = () => share && !drafts.isQueryDraftId(box.draftThreadId);
  let compare = false;
  let mounted = "new";
  const Box = () => {
    const draftKey = compare && !share ? drafts.composerDraftKey(drafts.NEW_COMPARE_DRAFT_ID) : key();
    const scope = { ...hooks, shareDraft: shares(), syncDraft: share, draftKey, draftScope: draftKey, text: box.composerText, ...box };
    new Function(...Object.keys(scope), compare ? compareCalls : calls)(...Object.values(scope));
    return null;
  };
  // A side chat's message box, which has no draft slot.
  let sideChat = false;
  let compareOverlay = false;
  const Compare = () => {
    const scope = { ...hooks, draftScope: key(), text: box.composerText };
    new Function(...Object.keys(scope), compareCalls)(...Object.values(scope));
    return null;
  };
  const Side = () => {
    const scope = { ...hooks, ...box, incognito: true, shareDraft: shares(), draftKey: key(), composerText: "", composerAttachmentSignature: "" };
    new Function(...Object.keys(scope), calls)(...Object.values(scope));
    return null;
  };
  // Each chat has its own message box; new chats share one.
  const view = open(() => [
    { type: Box, props: {}, key: compare ? "compare" : mounted },
    ...(sideChat ? [{ type: Side, props: {}, key: "side" }] : []),
    ...(compareOverlay ? [{ type: Compare, props: {}, key: "overlay" }] : []),
  ]);
  const settle = async () => {
    await view.settle();
    await new Promise((done) => later(done, 2));
    await view.settle();
  };
  const key = () => drafts.composerDraftKey(box.draftThreadId, shares());
  const pasteKey = () => drafts.composerPasteDraftKey(box.draftThreadId, shares());
  const show = async ({ thread, project = null, link, temporary = false, back = false, comparing = false }: { thread?: string; project?: string | null; link?: string; temporary?: boolean; back?: boolean; comparing?: boolean } = {}) => {
    compare = comparing;
    mounted = thread ?? "new";
    if (comparing) box.composerText = drafts.latestDraft(key());
    chat.getState().setIncognito(temporary);
    if (!thread && !back) chat.getState().setActiveThreadId(null);
    chat.getState().setActiveProjectId(project);
    if ((thread ?? link ?? drafts.NEW_CHAT_DRAFT_ID) !== box.draftThreadId) box.composerHasFiles = false;
    Object.assign(box, { incognito: temporary, threadListItemRemoteId: thread, draftThreadId: thread ?? link ?? drafts.NEW_CHAT_DRAFT_ID });
    await settle();
    // The text of the chat before stays on screen for a moment.
    box.composerText = temporary ? "" : drafts.latestDraft(key());
    box.composerAttachmentSignature = temporary || (thread && !share) ? "" : drafts.latestPasteDraft(pasteKey()).join() + savedFiles.map((file) => file.name).join();
    box.composerHasFiles = !temporary && !thread && !link && savedFiles.length > 0;
    await settle();
    if (thread) chat.getState().setActiveThreadId(thread);
    await settle();
  };
  await show(start);
  return {
    drafts,
    restoreFiles: async () => {
      box.composerHasFiles = savedFiles.length > 0;
      box.composerAttachmentSignature = savedFiles.map((file) => file.name).join();
      await settle();
    },
    show,
    openCompare: async () => {
      compareOverlay = true;
      await settle();
    },
    openSideChat: async (opened: boolean) => {
      sideChat = opened;
      await settle();
    },
    // The setting is on another page, and the chat is still there behind it.
    setShare: async (on: boolean) => {
      if (on) drafts.adoptCurrentDraft();
      share = on;
      await settle();
      box.composerText = drafts.latestDraft(key());
      await settle();
    },
    // The first send gives the chat its id, and the box stays.
    firstSave: async (thread: string) => {
      Object.assign(box, { threadListItemRemoteId: thread, draftThreadId: thread });
      await settle();
      chat.getState().setActiveThreadId(thread);
      box.composerText = drafts.latestDraft(key());
      await settle();
    },
    // The box is emptied right after the switch, unless the draft goes along into a project.
    leaveLink: async (fileStays: boolean) => {
      box.draftThreadId = drafts.NEW_CHAT_DRAFT_ID;
      const settled = settle();
      chat.getState().setActiveThreadId(null);
      box.composerText = drafts.latestDraft(key());
      box.composerHasFiles = fileStays;
      if (!fileStays) box.composerAttachmentSignature = "";
      await settled;
    },
    settle,
    store: chat.getState,
    isOff: () => chat.getState().draftMemoryOff.includes(""),
    text: () => box.composerText,
    switchMemory: async (off: boolean) => {
      chat.getState().setDraftMemoryOff(off);
      await settle();
    },
    failLater: () => {
      const scope = {
        ...hooks,
        ...drafts,
        useChatRuntimeStore: chat,
        aui: { composer: () => ({ getState: () => ({ text: box.composerText, attachments: [] }) }) },
        composerIdentity: "sent",
        threadListItemRemoteId: box.threadListItemRemoteId,
        draftKeyRef: { current: key() },
        pasteDraftKeyRef: { current: pasteKey() },
        draftThreadIdRef: { current: box.draftThreadId },
        draftScopeRef: { current: box.incognito ? "temporary" : key() },
        INCOGNITO_DRAFT_SCOPE: "temporary",
        justSentRef: {},
        stillOnScreen: () => false,
      };
      return new Function(...Object.keys(scope), failedSend)(...Object.values(scope)) as () => void;
    },
    fillSlot: async (link: string, text: string) => drafts.writeComposerDraft(drafts.composerDraftKey(link), text),
    shareWords: async (text: string) => {
      drafts.publishDraft(text, Symbol("dictation"));
      drafts.writeComposerDraft(key(), text);
    },
    type: async (text: string) => {
      box.composerText = text;
      await settle();
    },
    write: async ({ text = "", paste, file }: Waiting) => {
      drafts.stageComposerDraft(key(), text);
      drafts.writeComposerDraft(key(), text);
      if (shares()) drafts.publishDraft(text, Symbol("composer"));
      drafts.writePasteDraft(pasteKey(), paste ? [paste] : []);
      savedFiles = file ? [new File(["x"], file)] : [];
      box.composerText = text;
      box.composerAttachmentSignature = `${paste ?? ""}${file ?? ""}`;
      box.composerHasFiles = file !== undefined;
      await settle();
    },
  };
}

function holdFiles(): () => Promise<void> {
  let done = () => {};
  reading = new Promise((resolve) => (done = resolve));
  return () => (done(), reading!);
}

test.beforeEach(() => {
  savedFiles = [];
  reading = undefined;
  installLocalStorageFake();
  const session = new Map<string, string>();
  Object.assign(window, {
    sessionStorage: {
      getItem: (key: string) => session.get(key) ?? null,
      setItem: (key: string, value: string) => void session.set(key, value),
      removeItem: (key: string) => void session.delete(key),
    },
  });
});

for (const waiting of [{ text: "Something private" }, { paste: "A private page" }, { file: "lease.pdf" }] satisfies Waiting[]) {
  test(`Memory off for an unsent chat comes back with its ${Object.keys(waiting)[0]}, until it is sent`, async () => {
    let tab = await openTab();
    await tab.switchMemory(true);
    await tab.write(waiting);
    await tab.show({ thread: "another chat" });
    await tab.show();
    assert.equal(tab.isOff(), true, "another chat was open");
    tab = await openTab();
    assert.equal(tab.isOff(), true, "the page was reloaded");
    await tab.switchMemory(false);
    assert.equal((await openTab()).isOff(), false, "it was switched back on");
    await tab.switchMemory(true);
    await tab.write({});
    await tab.show({ thread: "the sent chat" });
    await tab.show();
    assert.equal(tab.isOff(), false, "the next new chat");
    await tab.write({ text: "Something else" });
    await tab.show({ thread: "another chat" });
    await tab.show();
    assert.equal(tab.isOff(), false, "written with Memory on");
    await tab.switchMemory(true);
    await tab.show({ thread: "another chat" });
    await tab.show();
    assert.equal(tab.isOff(), true, "and switched off again");
  });
}

test("Memory switched off after the text was written, and back on, comes back as it was", async () => {
  const tab = await openTab();
  await tab.write({ text: "Something private" });
  for (const off of [true, false]) {
    await tab.switchMemory(off);
    await tab.show({ thread: "another chat" });
    await tab.show();
    assert.equal(tab.isOff(), off);
    assert.equal((await openTab()).isOff(), off);
  }
});

test("with nothing waiting the choice ends as before: another chat, a reload, a temporary chat, cleared text", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  assert.equal((await openTab()).isOff(), false);
  await tab.show({ thread: "another chat" });
  await tab.show();
  assert.equal(tab.isOff(), false);
  await tab.switchMemory(true);
  await tab.write({ text: "Something private" });
  await tab.write({});
  assert.equal(tab.isOff(), true, "still the same chat");
  await tab.show({ temporary: true });
  await tab.show({ temporary: true, thread: "temporary chat" });
  await tab.show();
  assert.equal(tab.isOff(), false);
});

test("the choice still goes into a project and from a link's chat into a new chat", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  for (const project of ["beta", "alpha", null]) {
    await tab.show({ project });
    assert.equal(tab.isOff(), true);
  }
  const fromLink = await openTab({ link: "query-1" });
  assert.equal(fromLink.isOff(), false);
  await fromLink.switchMemory(true);
  await fromLink.show();
  assert.equal(fromLink.isOff(), true);
});

test("a link's chat keeps its choice with its text over a reload", async () => {
  const link = await openTab({ link: "query-1" });
  await link.switchMemory(true);
  await link.write({ text: "hello link" });
  assert.equal((await openTab({ link: "query-1" })).isOff(), true);
  assert.equal((await openTab()).isOff(), false);
});

test("the waiting choice reaches no chat that is opened instead", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.write({ file: "lease.pdf" });
  await tab.show({ thread: "another chat" });
  await tab.show({ temporary: true });
  assert.equal(tab.isOff(), false, "a temporary chat");
  const read = holdFiles();
  await tab.show();
  await tab.type("And tea");
  await tab.show({ link: "query-1" });
  await read();
  await tab.settle();
  assert.equal(tab.isOff(), false, "a link's chat, while the files were still read");
  await tab.show();
  assert.equal(tab.isOff(), true);
});

test("a chat left while its files are read does not stop the next one from keeping its choice", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.write({ file: "lease.pdf" });
  await tab.show({ thread: "another chat" });
  holdFiles();
  await tab.show();
  await tab.show({ link: "query-1" });
  await tab.switchMemory(true);
  await tab.write({ text: "hello link" });
  assert.equal((await openTab({ link: "query-1" })).isOff(), true);
});

test("a choice whose text was sent does not wait for the next text, unless that is typed while it still shows", async () => {
  for (const early of [true, false]) {
    const tab = await openTab();
    await tab.switchMemory(true);
    await tab.write({ text: "Something private" });
    await tab.write({});
    await tab.show({ thread: "the sent chat" });
    const read = holdFiles();
    await tab.show();
    if (early) await tab.write({ text: "Written before the files were read" });
    await read();
    await tab.settle();
    if (!early) await tab.write({ text: "Written after the files were read" });
    assert.equal(tab.isOff(), early);
    await tab.show({ thread: "another chat" });
    await tab.show();
    assert.equal(tab.isOff(), early);
    assert.equal((await openTab()).isOff(), early);
    await tab.switchMemory(false);
    await tab.write({});
  }
});

test("nothing is stored for a saved chat", async () => {
  const tab = await openTab();
  await tab.show({ thread: "another chat" });
  await tab.write({ text: "Written there" });
  await tab.show();
  await tab.switchMemory(true);
  await tab.show({ thread: "another chat" });
  assert.equal(localStorage.getItem("chat-draft-memory-off:another chat"), null);
});

test("a temporary chat and a link's chat leave the choice to the text that waits", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.write({ text: "Something private" });
  await tab.show({ temporary: true });
  await tab.show({ temporary: true, thread: "temporary chat" });
  await tab.show();
  assert.equal(tab.isOff(), true);
  const link = await openTab({ link: "query-2" });
  assert.equal(link.isOff(), false);
  await link.show({ back: true });
  assert.equal(link.isOff(), true);
  await link.show({ thread: "another chat" });
  await link.show({ link: "query-2" });
  await link.write({ text: "hello link" });
  await link.show({ thread: "sent from the link" });
  await link.show();
  assert.deepEqual([link.text(), link.isOff()], ["Something private", true]);
});

test("a chat opened behind the message box does not end the choice for its text", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.write({ text: "Something private" });
  const { setActiveThreadId } = tab.store();
  setActiveThreadId("a fork");
  await tab.settle();
  setActiveThreadId(null);
  await tab.settle();
  assert.equal(tab.isOff(), true);
});

test("each tab keeps the choice of the text it shows", async () => {
  const early = await openTab();
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.write({ text: "Something private" });
  await early.switchMemory(true);
  await early.switchMemory(false);
  assert.equal((await openTab()).isOff(), true, "a tab that shows the text later");
  await early.write({ text: "Something else" });
  assert.deepEqual([(await openTab()).isOff(), tab.isOff()], [false, true]);
  await tab.write({ text: "Something private and more" });
  assert.equal((await openTab()).isOff(), true);
  await early.show({ thread: "another chat" });
  await early.show();
  assert.deepEqual([early.text(), early.isOff()], ["Something else", false]);
});

test("a draft shared by all chats keeps its choice", async () => {
  for (const waiting of [{ text: "Something private" }, { paste: "A private page" }]) {
    const tab = await openTab({ share: true });
    await tab.switchMemory(true);
    await tab.write(waiting);
    await tab.show({ thread: "another chat" });
    await tab.show();
    assert.equal(tab.isOff(), true);
    assert.equal((await openTab({ share: true })).isOff(), true);
  }
});

for (const sentFrom of [{ thread: "another chat" }, { comparing: true }]) {
  test(`a shared draft sent from ${sentFrom.thread ?? "Compare"} ends its choice`, async () => {
    const drafts: Waiting[] = [{ text: "Something private" }];
    if (sentFrom.thread) drafts.push({ paste: "A private page" }, { file: "lease.pdf" });
    for (const waiting of drafts) {
      const tab = await openTab({ share: true });
      await tab.switchMemory(true);
      await tab.write(waiting);
      await tab.show({ thread: "another chat" });
      await tab.show(sentFrom);
      await tab.write({});
      await tab.write({ text: "A follow-up" });
      await tab.show({ thread: "another chat" });
      await tab.show();
      assert.deepEqual([tab.text(), tab.isOff()], ["A follow-up", false]);
      assert.equal((await openTab({ share: true })).isOff(), false);
    }
  });
}

test("sending a shared draft in Compare resets the composer behind it", async () => {
  const tab = await openTab({ share: true });
  await tab.switchMemory(true);
  await tab.write({ text: "Private question" });
  const restored = await openTab({ share: true });
  assert.equal(restored.isOff(), true);
  await restored.openCompare();
  await restored.write({});
  await restored.write({ text: "Next question" });
  assert.equal(restored.isOff(), false);
  assert.equal((await openTab({ share: true })).isOff(), false);
});

test("a shared draft keeps its choice in a saved chat and Compare while any of it waits", async () => {
  for (const waiting of [{ paste: "A private page" }, { file: "lease.pdf" }] satisfies Waiting[]) {
    const tab = await openTab({ share: true });
    await tab.switchMemory(true);
    await tab.write({ text: "Something private", ...waiting });
    await tab.show({ thread: "another chat" });
    await tab.show({ comparing: true });
    await tab.write(waiting);
    await tab.show({ thread: "another chat" });
    await tab.show();
    assert.equal(tab.isOff(), true);
  }
});

test("answering a question in a saved chat leaves the choice to the shared draft that returns", async (t) => {
  const tab = await openTab({ share: true });
  await tab.switchMemory(true);
  await tab.write({ text: "Something private" });
  await tab.show({ thread: "another chat" });
  t.mock.timers.enable({ apis: ["setTimeout"] });
  await tab.write({});
  await tab.write({ text: "Something private" });
  t.mock.timers.tick(1);
  await tab.settle();
  t.mock.timers.reset();
  await tab.show();
  assert.equal(tab.isOff(), true);
});

test("a tab that shows a shared draft in a saved chat or Compare has its choice too, once another tab sent it", async () => {
  for (const start of [{ thread: "another chat" }, { comparing: true }]) {
    installLocalStorageFake();
    Object.assign(window, { sessionStorage: localStorage });
    const tab = await openTab({ share: true });
    await tab.switchMemory(true);
    await tab.write({ text: "Something private" });
    const late = await openTab({ share: true, ...start });
    await tab.write({});
    await tab.show({ thread: "the sent chat" });
    await tab.show();
    await late.show();
    assert.deepEqual([late.text(), late.isOff()], ["Something private", true]);
  }
});

test("a chat left for a saved one while its files are read does not switch Memory off elsewhere", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.write({ file: "lease.pdf" });
  await tab.show({ thread: "another chat" });
  const read = holdFiles();
  await tab.show();
  await tab.show({ thread: "another chat" });
  await tab.show({ link: "query-1" });
  await read();
  await tab.settle();
  assert.equal(tab.isOff(), false);
  await tab.show();
  assert.equal(tab.isOff(), true);
});

test("text a failed send puts back keeps its choice, even after another new chat was open", async () => {
  for (const off of [true, false]) {
    const tab = await openTab();
    await tab.switchMemory(off);
    await tab.write({ text: "Something private" });
    const fail = tab.failLater();
    await tab.write({});
    await tab.show({ thread: "the sent chat" });
    await tab.show();
    fail();
    await tab.show({ thread: "another chat" });
    await tab.show();
    assert.deepEqual([tab.text(), tab.isOff()], ["Something private", off]);
    assert.equal((await openTab()).isOff(), off);
  }
});

test("sharing the draft of another chat leaves the choice to the new chat's own draft", async () => {
  for (const stayed of [false, true]) {
    installLocalStorageFake();
    const tab = await openTab();
    await tab.switchMemory(true);
    await tab.write({ text: "Something private" });
    await tab.show({ thread: "another chat" });
    await tab.write({ text: "Written there" });
    if (stayed) await tab.show();
    await tab.setShare(true);
    if (!stayed) await tab.show();
    assert.deepEqual([tab.text(), tab.isOff()], ["Written there", false]);
    assert.equal((await openTab({ share: true })).isOff(), false);
    await tab.show({ thread: "another chat" });
    await tab.setShare(false);
    await tab.show();
    assert.deepEqual([tab.text(), tab.isOff()], ["Something private", true]);
    assert.equal((await openTab()).isOff(), true);
  }
});

test("a new chat's draft takes its choice along when it becomes the shared one", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.write({ text: "Something private" });
  await tab.show({ thread: "another chat" });
  await tab.setShare(true);
  await tab.show();
  assert.deepEqual([tab.text(), tab.isOff()], ["Something private", true]);
  assert.equal((await openTab({ share: true })).isOff(), true);
  await tab.show({ thread: "another chat" });
  await tab.setShare(false);
  await tab.show();
  await tab.write({ text: "Something else" });
  assert.equal(tab.isOff(), false);
});

test("text that waits in a new chat with Memory on does not take the choice of a link's chat", async () => {
  for (const waiting of [{ text: "Something else" }, { file: "recipe.pdf" }] satisfies Waiting[]) {
    const tab = await openTab();
    await tab.write(waiting);
    await tab.show({ link: "query-1" });
    await tab.switchMemory(true);
    await tab.show();
    assert.equal(tab.isOff(), false);
    assert.equal((await openTab()).isOff(), false);
  }
});

test("a link opened from a new chat with Memory off still has it off, until it is switched on there", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.fillSlot("query-1", "hello link");
  await tab.show({ link: "query-1" });
  assert.equal(tab.isOff(), true);
  await tab.switchMemory(false);
  await tab.show();
  await tab.switchMemory(true);
  await tab.show({ link: "query-1" });
  assert.equal(tab.isOff(), false);
});

for (const left of [false, true]) {
  test(`a choice made while the files are read is kept${left ? ", also when the chat is left before" : ""}`, async () => {
    for (const off of [true, false]) {
      const tab = await openTab();
      await tab.switchMemory(true);
      await tab.write({ text: "Something private" });
      await tab.write({});
      await tab.show({ thread: "the sent chat" });
      const read = holdFiles();
      await tab.show();
      await tab.switchMemory(true);
      await tab.write({ text: "Written before the files were read" });
      if (!off) await tab.switchMemory(false);
      if (left) await tab.show({ thread: "another chat" });
      await read();
      await tab.settle();
      await tab.show({ thread: "another chat" });
      await tab.show();
      assert.equal(tab.isOff(), off);
      assert.equal((await openTab()).isOff(), off);
      await tab.write({});
    }
  });
}

test("files that stay in the shared draft keep their choice when its text is replaced", async (t) => {
  const { keepDraftFiles } = await import("../src/features/chat/utils/draft-files.ts");
  t.after(() => keepDraftFiles("chat-draft:latest", []));
  for (const file of [true, false]) {
    const tab = await openTab({ share: true });
    await tab.switchMemory(true);
    await tab.write({ text: "Something private" });
    await keepDraftFiles("chat-draft:latest", file ? [new File(["x"], "lease.pdf")] : []);
    await tab.setShare(false);
    await tab.show({ thread: "another chat" });
    await tab.write({ text: "Written there" });
    await tab.setShare(true);
    await tab.show();
    assert.deepEqual([tab.text(), tab.isOff()], ["Written there", file]);
  }
});

for (const file of [true, false]) {
  test(`Memory stays off while the replaced shared draft's files are checked, file=${file}`, async () => {
    const tab = await openTab({ coldFiles: true });
    await tab.write({ text: "New text" });
    tab.drafts.keepDraftMemoryOff("chat-draft:latest", true);
    const finish = holdFiles();
    await tab.setShare(true);
    savedFiles = file ? [new File(["x"], "private.pdf")] : [];
    await tab.restoreFiles();
    assert.equal(tab.store().draftMemoryOff.includes(""), true, "choice captured by a send before the read finishes");
    await finish();
    await tab.settle();
    assert.equal(tab.isOff(), file);
  });
}

test("New chat pressed again while the files are read does not switch Memory back on", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  const read = holdFiles();
  await tab.show();
  await tab.write({ text: "Something private" });
  await tab.show();
  assert.equal(tab.isOff(), true);
  await read();
  await tab.settle();
  assert.equal(tab.isOff(), true);
  assert.equal((await openTab()).isOff(), true);
});

test("switching Memory in a tab that shows an older draft leaves the choice of the newer one alone", async () => {
  for (const newer of [{ text: "Something private and more" }, { text: "Something", paste: "A private page" }] satisfies Waiting[]) {
    installLocalStorageFake();
    const first = await openTab();
    await first.switchMemory(true);
    await first.write({ text: "Something" });
    const old = await openTab();
    await first.write(newer);
    await old.switchMemory(false);
    assert.deepEqual([old.isOff(), first.isOff()], [false, true]);
    assert.equal((await openTab()).isOff(), true);
    await old.write({ text: "Written with Memory on" });
    assert.equal((await openTab()).isOff(), false);
  }
});

test("a draft that becomes the shared one never shows the choice of the draft it replaces", async () => {
  const { keepDraftFiles } = await import("../src/features/chat/utils/draft-files.ts");
  const tab = await openTab({ share: true });
  await tab.switchMemory(true);
  await tab.write({ text: "Something private" });
  await tab.show({ thread: "another chat" });
  await tab.setShare(false);
  await tab.show();
  await tab.write({ text: "Written with Memory on" });
  const read = holdFiles();
  await tab.setShare(true);
  assert.deepEqual([tab.text(), tab.isOff()], ["Written with Memory on", false]);
  await read();
  await tab.settle();
  await tab.type("Written with Memory on, and more");
  assert.equal(tab.isOff(), false);
  assert.equal((await openTab({ share: true })).isOff(), false);
  await keepDraftFiles("chat-draft:latest", []);
});

test("switching Memory in a tab that shows older files leaves the choice of the newer ones alone", async () => {
  const rows = new Map<string, { key: string }>();
  let saving: Promise<void> | undefined;
  let broken = false;
  class FakeDexie {
    version = () => ({ stores: () => undefined });
    drafts = {
      get: async (key: string) => (broken ? Promise.reject(new Error("disk I/O error")) : rows.get(key)),
      put: async (row: { key: string }) => (await saving, void rows.set(row.key, row)),
      delete: async (key: string) => void rows.delete(key),
      orderBy: () => ({ reverse: () => ({ primaryKeys: async () => [...rows.keys()] }) }),
    };
  }
  Object.assign(globalThis, { FakeDexie });
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      const tab = context.parentURL?.match(/\?files=\d+$/)?.[0];
      if (tab && specifier === "dexie") return { url: "data:text/javascript,export default globalThis.FakeDexie", shortCircuit: true };
      const resolved = next(specifier, context);
      return tab && resolved.url.endsWith("/draft-files.ts") ? { ...resolved, url: resolved.url + tab } : resolved;
    },
  });
  const key = "chat-draft:__new__";
  const stored = "chat-draft-memory-off:__new__";
  const openFiles = async (tab: number) => ({
    ...((await import(`${CHAT}utils/composer-draft.ts?files=${tab}`)) as Drafts),
    ...((await import(`${CHAT}utils/draft-files.ts?files=${tab}`)) as typeof import("../src/features/chat/utils/draft-files.ts")),
  });
  const [first, old] = [await openFiles(1), await openFiles(2)];
  hooks.deregister();
  const switchOn = async (tab: typeof old) => {
    tab.keepDraftMemoryOff(key, false);
    await new Promise((done) => later(done, 5));
    return localStorage.getItem(stored) === null;
  };
  await first.keepDraftFiles(key, [new File(["x"], "recipe.pdf", { lastModified: 1 })]);
  first.keepDraftMemoryOff(key, true);
  assert.deepEqual([(await old.draftFiles(key)).length, old.draftMemoryIsOff(key)], [1, true]);
  assert.equal(await switchOn(old), true, "both show the same file");
  first.keepDraftMemoryOff(key, true);
  await first.keepDraftFiles(key, [new File(["x"], "lease.pdf", { lastModified: 1 })]);
  assert.equal(await switchOn(old), false, "the first tab has another file since");
  await first.keepDraftFiles(key, [new File(["y"], "recipe.pdf", { lastModified: 1 })]);
  assert.equal(await switchOn(old), false, "matching file metadata does not give an older tab ownership");
  await first.keepDraftFiles(key, [new File(["x"], "lease.pdf", { lastModified: 1 })]);
  broken = true;
  Object.assign(globalThis, { indexedDB: {} });
  assert.equal(await switchOn(old), false, "what is saved cannot be read");
  Reflect.deleteProperty(globalThis, "indexedDB");
  broken = false;
  assert.equal(await switchOn(first), true);

  const attachments = [{ id: "a", file: (await first.draftFiles(key))[0]! }];
  const { useDraftFiles } = loadWithStubs<typeof import("../src/features/chat/hooks/use-draft-files.ts")>(new URL("hooks/use-draft-files.ts", CHAT), {
    react,
    "@assistant-ui/react": { useAui: () => aui },
    "../utils/composer-draft": first,
    "../utils/draft-files": first,
    "../utils/pasted-text": { draftPasteOf: () => undefined },
  });
  const aui = { composer: () => ({ getState: () => ({ isEditing: true, attachments }) }) };
  Object.assign(window, { setTimeout, clearTimeout });
  const view = open(() => (useDraftFiles(key, "scope", attachments.map(({ id }) => id).join(), () => {}, () => {}), null));
  await view.settle();
  await old.keepDraftFiles(key, await first.draftFiles(key));
  let saved = () => {};
  saving = new Promise((done) => (saved = done));
  first.keepDraftMemoryOff(key, true);
  attachments.push({ id: "b", file: new File(["x"], "private.pdf", { lastModified: 1 }) });
  await view.settle();
  assert.equal(await switchOn(old), true, "the other file is not saved yet");
  saved();
  await view.settle();
  assert.notEqual(localStorage.getItem(stored), null);

  const { unsentFiles: _, ...helpers } = first;
  const scope = {
    ...helpers,
    aui: { composer: () => ({ getState: () => ({ text: "", attachments: [{ file: new File(["x"], "sent.pdf", { lastModified: 1 }) }] }) }) },
    composerIdentity: "sent",
    draftKeyRef: { current: key },
    draftThreadIdRef: { current: "__new__" },
    pasteDraftKeyRef: { current: "pastes" },
    draftScopeRef: { current: key },
    INCOGNITO_DRAFT_SCOPE: "temporary",
    justSentRef: {},
    stillOnScreen: () => false,
    draftPasteOf: () => undefined,
    returnDraftMemoryOff: (slot: string) => first.keepDraftMemoryOff(slot, true),
  };
  const fail = new Function(...Object.keys(scope), failedSend)(...Object.values(scope)) as () => void;
  for (const tab of [first, old]) await tab.keepDraftFiles(key, []);
  saving = new Promise((done) => (saved = done));
  fail();
  assert.equal(await switchOn(old), true, "the file that comes back is not saved yet");
  saved();
  await new Promise((done) => later(done, 5));
  assert.deepEqual([rows.has(key), localStorage.getItem(stored) !== null], [true, true]);
});

test("a private file added while older files are still read keeps Memory off", async () => {
  const tab = await openTab();
  await tab.write({ file: "recipe.pdf" });
  await tab.show({ link: "query-1" });
  await tab.switchMemory(true);
  const read = holdFiles();
  await tab.show();
  await tab.write({ file: "lease.pdf" });
  assert.equal(tab.isOff(), true);
  await read();
  await tab.settle();
  assert.equal(tab.isOff(), true);
  assert.equal((await openTab()).isOff(), true);
});

test("a shared draft that a failed send puts back keeps its choice over what another tab saved", async () => {
  const tab = await openTab({ share: true });
  const other = await openTab({ share: true });
  await tab.switchMemory(true);
  await tab.write({ text: "Something private" });
  const fail = tab.failLater();
  await tab.write({});
  await tab.show({ thread: "the sent chat" });
  await other.write({ text: "Written in another tab" });
  fail();
  await tab.show({ thread: "another chat" });
  const late = await openTab({ share: true });
  assert.deepEqual([late.text(), late.isOff()], ["Something private", true]);
});

test("a failed send switches Memory off in the new chat that gets its files back", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.write({ file: "lease.pdf" });
  const fail = tab.failLater();
  await tab.write({});
  await tab.show({ thread: "the sent chat" });
  await tab.show();
  assert.equal(tab.isOff(), false);
  fail();
  await tab.settle();
  await tab.write({ text: "Something else", file: "lease.pdf" });
  assert.equal(tab.isOff(), true);
  await tab.show({ thread: "another chat" });
  await tab.show();
  assert.equal(tab.isOff(), true);
});

test("dictated words that arrive after the chat was left keep its choice", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.show({ thread: "another chat" });
  await tab.fillSlot("__new__", "Something private");
  await tab.show();
  assert.deepEqual([tab.text(), tab.isOff()], ["Something private", true]);
});

test("a file left with Memory off has it off before it is read, and a choice made meanwhile stays", async () => {
  for (const chosen of [null, false, true]) {
    installLocalStorageFake();
    const first = await openTab();
    await first.switchMemory(true);
    await first.write({ file: "lease.pdf" });
    const read = holdFiles();
    const tab = await openTab();
    assert.equal(tab.isOff(), true, "before the files are read");
    if (chosen !== null) await tab.switchMemory(false);
    if (chosen) await tab.switchMemory(true);
    await read();
    await tab.settle();
    const off = chosen ?? true;
    assert.equal(tab.isOff(), off);
    await tab.show({ thread: "another chat" });
    await tab.show();
    assert.equal(tab.isOff(), off);
    assert.equal((await openTab()).isOff(), off);
  }
});

test("with no file left, Memory goes back on after the read unless it was switched off meanwhile", async () => {
  for (const chosen of [false, true]) {
    const tab = await openTab();
    await tab.switchMemory(true);
    await tab.write({ text: "Something private" });
    await tab.write({});
    await tab.show({ thread: "the sent chat" });
    const read = holdFiles();
    await tab.show();
    if (chosen) for (const off of [false, true]) await tab.switchMemory(off);
    await read();
    await tab.settle();
    assert.equal(tab.isOff(), chosen);
    await tab.switchMemory(false);
  }
});

test("leaving Temporary adopts the other tab's Memory choice with its newer draft", async () => {
  const tab = await openTab();
  await tab.write({ text: "First" });
  tab.drafts.takeDraftIntoMemory("nonce");
  await tab.show({ temporary: true, back: true });
  const other = await openTab();
  await other.switchMemory(true);
  await other.write({ text: "Second" });
  assert.equal(tab.drafts.returnDraftFromMemory("nonce", false), false);
  await tab.show();
  assert.deepEqual([tab.text(), tab.isOff()], ["Second", true]);
});

test("enabling sharing during Temporary restores the question with Memory off", async () => {
  const tab = await openTab();
  await tab.switchMemory(true);
  await tab.write({ text: "Private" });
  tab.drafts.takeDraftIntoMemory("nonce");
  await tab.show({ temporary: true, back: true });
  await tab.setShare(true);
  assert.equal(tab.drafts.returnDraftFromMemory("nonce", true), true);
  await tab.show({ back: true });
  assert.deepEqual([tab.text(), tab.isOff()], ["Private", true]);
  assert.equal((await openTab({ share: true })).isOff(), true);
});

test("checking Memory does not claim another tab's draft when starting Temporary chat", async () => {
  for (const paste of [false, true]) {
    const tab = (await import(`${CHAT}utils/composer-draft.ts?ownership=${paste}`)) as Drafts;
    const key = tab.composerDraftKey("__new__");
    const pastes = tab.composerPasteDraftKey("__new__");
    tab.writeComposerDraft(key, "mine");
    tab.writePasteDraft(pastes, ["mine"]);
    const changed = paste ? pastes : key;
    const other = paste ? '["other"]' : "other";
    localStorage.setItem(changed, other);
    tab.keepDraftMemoryOff(key, true);
    tab.keepDraftMemoryOff(key, false);
    await new Promise((done) => later(done, 5));
    tab.takeDraftIntoMemory("new-chat");
    assert.equal(localStorage.getItem(changed), other);
  }
});

test("Memory switched off in one tab stays, while another one is clearing its own choice", async () => {
  const drafts = [];
  for (const tab of ["a", "b"]) drafts.push((await import(`${CHAT}utils/composer-draft.ts?clearing=${tab}`)) as Drafts);
  const [a, b] = drafts;
  const key = "chat-draft:__new__";
  a.writeComposerDraft(key, "Something private");
  assert.deepEqual([b.latestDraft(key), b.draftMemoryIsOff(key)], ["Something private", false]);
  a.keepDraftMemoryOff(key, true);
  a.keepDraftMemoryOff(key, false);
  b.keepDraftMemoryOff(key, true);
  await new Promise((done) => later(done, 5));
  assert.notEqual(localStorage.getItem("chat-draft-memory-off:__new__"), null);
  a.keepDraftMemoryOff(key, false);
  await new Promise((done) => later(done, 5));
  assert.equal(localStorage.getItem("chat-draft-memory-off:__new__"), null);
});

test("a read that ends after its chat was left changes nothing for the words that arrived since", async () => {
  const first = await openTab();
  await first.switchMemory(true);
  await first.write({ text: "Something private" });
  await first.write({});
  const read = holdFiles();
  const tab = await openTab();
  await tab.show({ thread: "another chat" });
  await tab.fillSlot("__new__", "Dictated and private");
  await read();
  await tab.settle();
  await tab.show();
  assert.deepEqual([tab.text(), tab.isOff()], ["Dictated and private", true]);
  assert.equal((await openTab()).isOff(), true);
});

test("words that arrive in a shared draft while its files are read keep its choice", async () => {
  const tab = await openTab({ share: true });
  await tab.switchMemory(true);
  await tab.write({ text: "Something private" });
  await tab.show({ thread: "another chat" });
  const read = holdFiles();
  await tab.write({});
  await tab.shareWords("Dictated and private");
  await read();
  await tab.settle();
  await tab.show();
  assert.deepEqual([tab.text(), tab.isOff()], ["Dictated and private", true]);
});

for (const closed of [false, true]) {
  test(`a failed send switches Memory off again beside a side chat${closed ? " that was closed" : ""}`, async () => {
    const tab = await openTab();
    await tab.switchMemory(true);
    await tab.write({ text: "Something private" });
    const fail = tab.failLater();
    await tab.write({});
    await tab.openSideChat(true);
    if (closed) await tab.openSideChat(false);
    await tab.switchMemory(false);
    fail();
    await tab.write({ text: "Something private" });
    assert.equal(tab.isOff(), true);
    assert.equal((await openTab()).isOff(), true);
  });
}

for (const on of [true, false]) {
  test(`a file added with Memory off keeps it off when sharing is switched ${on ? "on" : "off"} and other text comes in`, async () => {
    for (const off of [true, false]) {
      installLocalStorageFake();
      const tab = await openTab({ share: !on });
      await tab.setShare(on);
      await tab.write({ text: "Written with Memory on" });
      const other = await openTab({ share: !on });
      await other.switchMemory(off);
      await other.write({ file: "lease.pdf" });
      await other.setShare(on);
      assert.deepEqual([other.text(), other.isOff()], ["Written with Memory on", off]);
      await other.type("Written with Memory on, and more");
      assert.equal(other.isOff(), off);
      assert.equal((await openTab({ share: on })).isOff(), off);
    }
  });
}

test("text and pastes that stay behind when sharing is switched leave their choice there", async () => {
  for (const waiting of [{ text: "Something private" }, { paste: "A private page" }] satisfies Waiting[]) {
    installLocalStorageFake();
    const tab = await openTab();
    await tab.write({ text: "Written with Memory on" });
    const other = await openTab({ share: true });
    await other.switchMemory(true);
    await other.write(waiting);
    await other.setShare(false);
    assert.deepEqual([other.text(), other.isOff()], ["Written with Memory on", false]);
    await other.setShare(true);
    assert.equal(other.isOff(), true);
  }
});

test("a file goes along with Memory off from a link's chat into a project, but not when the box is emptied", async () => {
  for (const stays of [true, false]) {
    installLocalStorageFake();
    const tab = await openTab();
    await tab.write({ text: "Written with Memory on" });
    await tab.show({ link: "query-1" });
    await tab.switchMemory(true);
    await tab.write({ file: "lease.pdf" });
    await tab.leaveLink(stays);
    assert.equal(tab.isOff(), stays);
  }
});

for (const share of [true, false]) {
  for (const link of ["query-1", undefined]) {
    test(`a file that waits when ${link ? "a link's" : "a new"} chat is saved keeps Memory off, sharing=${share}`, async () => {
      for (const off of [true, false]) {
        for (const text of ["", "Written with Memory on"]) {
          installLocalStorageFake();
          const before = await openTab({ share });
          if (link) await before.write({ text });
          const tab = await openTab({ share, link });
          await tab.switchMemory(off);
          await tab.write({ file: "lease.pdf" });
          await tab.firstSave("saved");
          if (!share) await tab.setShare(true);
          await tab.show({ thread: "another chat" });
          await tab.show();
          assert.equal(tab.isOff(), off);
          assert.equal((await openTab({ share: true })).isOff(), off);
        }
      }
    });
  }
}

test("a chat that is saved with nothing waiting leaves the shared draft its own choice", async () => {
  for (const off of [true, false]) {
    installLocalStorageFake();
    const before = await openTab({ share: true });
    await before.switchMemory(off);
    await before.write({ text: "Waits in the shared draft" });
    const tab = await openTab({ share: true, link: "query-1" });
    await tab.switchMemory(!off);
    await tab.fillSlot("query-1", "");
    await tab.firstSave("saved");
    await tab.show({ thread: "another chat" });
    await tab.show();
    assert.deepEqual([tab.text(), tab.isOff()], ["Waits in the shared draft", off]);
  }
});
