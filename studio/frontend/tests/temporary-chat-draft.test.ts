// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { afterEach, test } from "node:test";

import { DraftScopedAttachmentAdapter } from "../src/features/chat/draft-attachment-adapter.ts";
import * as accept from "../src/features/chat/open-document-accept.ts";
import { convertedImageType } from "../src/features/chat/image-normalize.ts";
import * as photos from "../src/features/chat/photo-edit.ts";
import * as guards from "../src/features/chat/utils/composer-send-guard.ts";
import * as draftPick from "../src/features/chat/utils/draft-project-pick.ts";
import { hasPreStreamRunReservation, releasePreStreamRunReservation, reservePreStreamRun } from "../src/features/chat/utils/pre-stream-run-reservation.ts";
import { createPastedTextFile, draftPasteOf } from "../src/features/chat/utils/pasted-text.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

type Row = { key: string; files: { name: string; file?: File }[] };
const rows = new Map<string, Row>();
const written: string[] = [];
let refuseWrite: ((row: Row) => boolean) | undefined;
let clock = Date.now();
Date.now = () => (clock += 1);
let databaseBusy: Promise<void> | undefined;
Object.assign(globalThis, {
  FakeDexie: class {
    drafts = {
      db: { transaction: (_mode: string, _table: unknown, run: () => Promise<void>) => run() },
      get: async (key: string) => {
        await databaseBusy;
        const row = rows.get(key);
        const files = row?.files.map((saved) => {
          if (!saved.file) return saved;
          const { file } = saved;
          const arrayBuffer = async () => (rows.get(key) === row ? file.arrayBuffer() : assert.fail("the record is gone"));
          return { ...saved, file: Object.assign(new File([file], file.name, file), { arrayBuffer }) };
        });
        return row && { ...row, files };
      },
      put: async (row: Row) => {
        // Dexie wraps a full-disk error in an aborted transaction.
        if (refuseWrite?.(row)) {
          throw Object.assign(new Error("Transaction aborted"), {
            name: "AbortError",
            inner: new DOMException("Storage full", "QuotaExceededError"),
          });
        }
        written.push(...row.files.map(({ name }) => name));
        rows.set(row.key, row);
      },
      delete: async (key: string) => void rows.delete(key),
      bulkDelete: async () => {},
      orderBy: () => ({ reverse: () => ({ primaryKeys: async () => [...rows.keys()] }) }),
    };
    version = () => ({ stores: () => undefined });
  },
});
registerHooks({
  resolve(specifier, context, next) {
    if (specifier === "dexie") return { url: "data:text/javascript,export default globalThis.FakeDexie", shortCircuit: true };
    const resolved = next(specifier, context);
    const tab = context.parentURL?.match(/\?tab=\d+$/)?.[0];
    return tab && resolved.url.endsWith("/draft-files.ts") ? { ...resolved, url: resolved.url + tab } : resolved;
  },
});
const storage = () => {
  const items = new Map<string, string>();
  return {
    items,
    getItem: (key: string) => items.get(key) ?? null,
    setItem: (key: string, value: string) => {
      written.push(value);
      items.set(key, value);
    },
    removeItem: (key: string) => void items.delete(key),
  };
};
const [local, session] = [storage(), storage()];
Object.assign(globalThis, { window: { localStorage: local, sessionStorage: session, setTimeout, clearTimeout }, requestAnimationFrame: setImmediate });
const stored = () => [
  ...local.items.values(),
  ...session.items.values(),
  ...[...rows.values()].flatMap(({ files }) => files.map(({ name }) => name)),
];
afterEach(() => {
  refuseWrite = undefined;
  for (const kept of [local.items, session.items, rows]) kept.clear();
});

const compiled = (code: string) => ts.transpileModule(code, { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText;
const slice = (source: string, from: string, to: string, after = 0) => {
  const start = source.indexOf(from, after);
  return start < 0 ? "" : source.slice(start, source.indexOf(to, start) + to.length);
};
const thread = readSrc("components/assistant-ui/thread.tsx");
const composerStart = thread.lastIndexOf("  const detached = useInDetachedChat();", thread.indexOf("  const draftThreadId ="));
const composerCode = compiled(`return function render(props) {
  const {runtimeId: threadListItemId, remoteId: threadListItemRemoteId, text: composerText} = props;
  const composerIdentity = threadListItemId, requestedThread = props.search.thread ?? threadListItemId;
  const composerAttachmentSignature = props.attachments.map(({id}) => id).join(',');
  const useChatRuntimeStore = (select) => select({incognito: props.incognito});
  useChatRuntimeStore.getState = () => ({incognitoKeepsChat: props.keepsChat});
  const useInDetachedChat = () => false, useContext = () => props.search.new ?? null, NewChatNonceContext = null;
  const useChatPreferencesStore = (select) => select({shareComposerDraft: props.share});
  const justSentRef = useRef(null), draftKeyRef = useRef(null), imeSessionOpenRef = useRef(false);
  const setIsWritingExpanded = () => {}, setDraftFilesRestoring = () => {}, cancelHeldSend = () => {};
  ${thread.slice(composerStart, thread.indexOf("  // react-textarea-autosize re-measures", composerStart))}
  return () => { armJustSent(props.text); clearStoredDraft(); props.attachments = []; aui.composer().setText(''); };
}`);
const page = readSrc("features/chat/chat-page.tsx");
const toggleCode = compiled(`${slice(page, "const toggleIncognito = useCallback(", "  }, [navigate, search]);")}
const shown = () => { ${slice(page, "  const newChatsShown = useRef", " setIncognito]);")} };
return { toggleIncognito, shown };`);

const provider = readSrc("features/chat/runtime-provider.tsx");
const ownerCode = compiled(`${slice(provider, "function getAttachmentDraft(", "\n}\n")}
${slice(provider, "function useTemporaryEnds(", "\n}\n")}
const temporaryEnds = typeof useTemporaryEnds === "function" ? useTemporaryEnds(aui) : null;
return ${slice(provider, "() => {\n        const { id, remoteId }", "\n        };\n      }")};`);

type Shown = { id: string; file: File };
type Search = { new?: string; thread?: string; project?: string };
let tabs = 0;

async function openTab(initial: { search?: Search; share?: boolean; later?: boolean; byDefault?: boolean } = {}) {
  const tab = `?tab=${(tabs += 1)}`;
  const drafts = await import(`../src/features/chat/utils/composer-draft.ts${tab}`);
  const draftFiles = await import(`../src/features/chat/utils/draft-files.ts${tab}`);
  const props = {
    search: { new: "nonce-1" } as Search,
    runtimeId: "local-new",
    remoteId: undefined as string | undefined,
    incognito: false,
    keepsChat: false,
    share: false,
    byDefault: false,
    active: true,
    text: "",
    attachments: [] as Shown[],
    ...initial,
  };
  const notices: string[] = [];
  const slots: unknown[] = [];
  const timers = new Map<number, () => void>();
  let [cursor, ids, dirty] = [0, 0, true];
  let reading: Promise<void> | undefined;
  let pageShown: unknown[] = [];
  let newChatsShown: { current: unknown } | undefined;
  const temporaryThreads = new Set<string>();
  const newChatRef = { current: null as { nonce: string; threadId: string } | null };
  let effects: { slot: { deps: unknown[]; cleanup?: () => void }; setup: () => void | (() => void) }[] = [];
  const show = (attachments: Shown[]) => {
    props.attachments = attachments;
    dirty = true;
  };
  const composer = {
    getState: () => ({ isEditing: true, text: props.text, attachments: props.attachments.map((shown) => ({ ...shown, name: shown.file.name })) }),
    setText(text: string) {
      dirty ||= props.text !== text;
      props.text = text;
    },
    async addAttachment(file: File) {
      for await (const added of attachments.add({ file })) show([...props.attachments, added as unknown as Shown]);
    },
    attachment: ({ id }: { id: string }) => ({
      remove: async () => {
        await null;
        show(props.attachments.filter((shown) => shown.id !== id));
      },
    }),
    clearAttachments: async () => show([]),
  };
  const react = {
    useRef: (value: unknown) => (slots[cursor++] ??= { current: value }),
    useState: (value: unknown) => [(slots[cursor++] ??= typeof value === "function" ? value() : value)],
    useCallback: (fn: unknown) => fn,
    useEffect(setup: () => void | (() => void), deps: unknown[]) {
      const at = cursor++;
      const before = slots[at] as { deps: unknown[]; cleanup?: () => void } | undefined;
      if (before && deps.every((value, index) => typeof value === "function" || Object.is(value, before.deps[index]))) return;
      effects.push({ slot: (slots[at] = { deps, cleanup: before?.cleanup }), setup });
    },
  };
  const aui = { composer: () => composer, threadListItem: () => ({ getState: () => ({ remoteId: props.remoteId }) }) };
  const flagListeners: ((state: object, prev: object) => void)[] = [];
  const owner = new Function("aui", "newThreadSwitchStateRef", "isChatThreadDeleted", "isThreadIncognito", "detached", "useRef", "useEffect", "useChatRuntimeStore", ownerCode)(
    { threadListItem: () => ({ getState: () => ({ id: props.runtimeId, remoteId: props.remoteId }) }) },
    { current: { draftAttempt: 0 } },
    () => false,
    (id: string) => temporaryThreads.has(id),
    false,
    (current: unknown) => ({ current }),
    (effect: () => void) => effect(),
    { getState: () => ({ incognito: props.incognito }), subscribe: (listener: (typeof flagListeners)[number]) => void flagListeners.push(listener) },
  );
  const attachments = new DraftScopedAttachmentAdapter(
    {
      accept: "*",
      add: async ({ file }: { file: File }) => {
        await reading;
        const type = convertedImageType(file);
        const converted = type ? new File(["png"], file.name.replace(/\.[^.]*$/, type === "image/jpeg" ? ".jpg" : ".png"), { type, lastModified: file.lastModified }) : file;
        return { id: String((ids += 1)), file: converted } as never;
      },
      remove: async () => {},
      send: async () => assert.fail("sent"),
    },
    owner,
  );
  const { useDraftFiles } = loadWithStubs<{ useDraftFiles: unknown }>(new URL("../src/features/chat/hooks/use-draft-files.ts", import.meta.url), {
    "@assistant-ui/react": { useAui: () => aui },
    react,
    "../photo-edit": photos,
    "../utils/draft-files": draftFiles,
    "../utils/composer-draft": drafts,
    "../utils/pasted-text": { draftPasteOf },
  });
  const scope = {
    ...drafts,
    ...draftFiles,
    ...guards,
    ...accept,
    ...draftPick,
    ...react,
    aui,
    useDraftFiles,
    draftPasteOf,
    createPastedTextFile,
    INCOGNITO_DRAFT_SCOPE: "\0incognito",
    temporaryQueryDraft: () => "",
    clearTemporaryQueryDraft() {},
    flushResourcesSync: (run: () => unknown) => run(),
    toast: { error: (notice: string) => void notices.push(notice) },
    isThreadIncognito: (id: string) => temporaryThreads.has(id),
    setTimeout: (run: () => void) => (timers.set((ids += 1), run), ids),
    clearTimeout: (id: number) => void timers.delete(id),
  };
  const run = (code: string, extra = {}) => {
    const all: Record<string, unknown> = { ...scope, ...extra };
    return new Function(...Object.keys(all), code)(...Object.values(all));
  };
  const render = run(composerCode);
  let send: () => void;
  async function update(changes: Partial<typeof props> = {}) {
    if (changes.share && !props.share) drafts.adoptCurrentDraft();
    if (changes.incognito !== undefined) setIncognito(changes.incognito, props.keepsChat);
    Object.assign(props, changes);
    for (let page = [props.active, props.search.new, props.incognito]; page.some((dep, at) => dep !== pageShown[at]); ) {
      pageShown = page;
      chatPage().shown();
      page = [props.active, props.search.new, props.incognito];
    }
    let quiet = 0;
    for (let pass = 0; quiet < 3; pass++) {
      assert.ok(pass < 60, "draft effects did not settle");
      dirty = false;
      cursor = 0;
      effects = [];
      const now = { ...props };
      send = render(now);
      for (const { slot } of effects) slot.cleanup?.();
      for (const { slot, setup } of effects) slot.cleanup = setup() || undefined;
      await new Promise(setImmediate);
      quiet = dirty ? 0 : quiet + 1;
    }
  }
  const setIncognito = (incognito: boolean, keepsChat = false) => {
    const prev = { incognito: props.incognito };
    Object.assign(props, { incognito, keepsChat });
    for (const listener of flagListeners) listener({ incognito }, prev);
  };
  const chatPage = () =>
    run(toggleCode, {
      search: props.search,
      active: props.active,
      incognito: props.incognito,
      setIncognito,
      useLayoutEffect: (effect: () => void) => effect(),
      useRef: (value: unknown) => (newChatsShown ??= { current: value }),
      newChatRef,
      isThreadIncognito: (id: string) => temporaryThreads.has(id),
      requestTemporaryPromptQueueStop() {},
      newChatsStartTemporary: () => props.byDefault,
      isPendingNewThread: (id: string) => id === "local-new",
      hasPreStreamRunReservation,
      useChatPreferencesStore: { getState: () => ({ shareComposerDraft: props.share }) },
      navigate: ({ search }: { search: Search }) => void (props.search = search),
      useChatRuntimeStore: {
        getState: () => ({
          incognito: props.incognito,
          activeThreadId: props.remoteId ?? props.runtimeId,
          setIncognito,
          setActiveThreadId() {},
          setActiveProjectId() {},
        }),
      },
    });
  if (!initial.later) await update();
  const rebuild = () => {
    for (const slot of slots as ({ cleanup?: () => void } | null)[]) slot?.cleanup?.();
    slots.length = 0;
    return update();
  };
  const { startLibraryChat } = loadWithStubs<{ startLibraryChat: (navigate: unknown, handoff: { files: File[] }) => void }>(
    new URL("../src/features/library/start-chat.ts", import.meta.url),
    {
      "@/features/chat/stores/chat-preferences-store": { useChatPreferencesStore: { getState: () => ({ shareComposerDraft: props.share }) } },
      "@/features/chat/image-normalize": { convertedImageType },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: {
          getState: () => ({ incognito: props.incognito, setIncognito, setActiveThreadId() {}, setActiveProjectId() {}, giveUpDraft() {} }),
        },
      },
      "@/features/chat/utils/composer-draft": drafts,
      "@/features/chat/utils/draft-files": draftFiles,
      "@/features/chat/utils/temporary-chat-default": { newChatsStartTemporary: () => props.byDefault },
      "@/features/model-picker/model-config/model-config-handoff": { createModelConfigHandoffRequestId: () => `file-${(ids += 1)}` },
      "./chat-handoff-store": { useLibraryChatHandoffStore: { getState: () => ({ offer: (_target: string, { files }: { files: File[] }) => offered(files) }) } },
    },
  );
  let offered: (files: File[]) => void;
  return {
    rebuild,
    drafts,
    async chatAbout(file: File) {
      const files = await new Promise<File[]>((resolve) => {
        offered = resolve;
        // The runtime clears the attachments of the chat that is left.
        startLibraryChat(({ search }: { search: Search }) => update({ search, attachments: [] }), { files: [file] });
      });
      for (const given of files) await composer.addAttachment(given);
      await update();
    },
    props,
    notices,
    readSlowly() {
      let finish = () => {};
      reading = new Promise((resolve) => (finish = resolve));
      return finish;
    },
    update,
    type: (text: string) => update({ text }),
    async attach(...files: File[]) {
      for (const file of files) await composer.addAttachment(file);
      await update();
    },
    save() {
      for (const timer of [...timers.values()]) timer();
      timers.clear();
    },
    async press() {
      chatPage().toggleIncognito();
      await update();
    },
    async open(search: Search, saved?: string) {
      props.search = search;
      await update();
      await update({ incognito: false });
      if (saved) await update({ runtimeId: saved, remoteId: saved, text: "", attachments: [] });
    },
    newChat: (nonce: string, temporary = props.byDefault) => update({ search: { new: nonce }, incognito: temporary }),
    async visitPage() {
      await update({ active: false });
      await update({ incognito: props.byDefault });
      await update({ active: true });
    },
    sent(threadId: string) {
      newChatRef.current = { nonce: props.search.new!, threadId };
      temporaryThreads.add(threadId);
      return () => temporaryThreads.delete(threadId);
    },
    async back(search: Search) {
      props.search = search;
      await update();
      await update({ runtimeId: "local-new", remoteId: undefined });
    },
    async send() {
      send();
      show([]);
      await update();
    },
    shown: () => [props.text, ...props.attachments.map(({ file }) => file.name)].sort(),
  };
}

const file = (name: string) => new File(["x"], name, { lastModified: 1 });
const PASTE = "private paste ".repeat(400);
const PRIVATE = ["private question", "private.pdf", createPastedTextFile(PASTE).name].sort();
const isPrivate = (value: string) => value.includes("private");

async function withPrivateDraft(initial: Parameters<typeof openTab>[0] = {}) {
  const tab = await openTab(initial);
  await tab.type("private question");
  await tab.attach(createPastedTextFile(PASTE), file("private.pdf"));
  tab.save();
  assert.deepEqual(tab.shown(), PRIVATE);
  return tab;
}

for (const [address, search] of [
  ["a new chat", { new: "nonce-1" }],
  ["the first page", {}],
  ["a project", { project: "p" }],
  ["a link's chat", { new: "query-1" }],
  ["a Library chat", { new: "library-1" }],
] as [string, Search][])
  test(`turning on Temporary in ${address} keeps the draft on screen and takes it out of storage`, async () => {
    const tab = await withPrivateDraft({ search });
    const before = stored().sort();
    assert.ok(before.some(isPrivate));
    await tab.press();
    assert.equal(tab.props.incognito, true);
    assert.deepEqual([tab.shown(), stored()], [PRIVATE, []]);

    written.length = 0;
    await tab.type("private question, longer");
    await tab.attach(file("added.txt"));
    tab.save();
    assert.deepEqual(written, []);

    await tab.press();
    tab.save();
    assert.deepEqual([tab.props.incognito, tab.shown(), stored().sort()], [false, PRIVATE, before], "nothing typed while temporary is stored");
  });

for (const share of [false, true]) {
  test(`Chat about this keeps both drafts through reload and send, sharing=${share}`, async () => {
    const original = await withPrivateDraft({ share });
    const search = { new: "library-scores" };
    // The runtime clears the composer attachments on the Library handoff.
    await original.update({ search, attachments: [] });
    assert.deepEqual(original.shown(), [""]);
    await original.attach(file("scores.txt"));
    await original.type("Who won?");
    original.save();

    const library = await openTab({ search, share });
    assert.deepEqual(library.shown(), ["Who won?", "scores.txt"]);
    assert.deepEqual((await openTab({ share })).shown(), PRIVATE);
    await library.send();
    await library.update({ remoteId: "sent", search: { thread: "sent" } });
    assert.deepEqual((await openTab({ share })).shown(), PRIVATE);
    assert.ok(!stored().includes("scores.txt"));
    assert.ok(!stored().includes("Who won?"));
  });
}

test("a Library chat reloads a large paste from file storage like an ordinary chat", async () => {
  const search = { new: "library-large" };
  const chat = await openTab({ search });
  const pasted = createPastedTextFile("large paste ".repeat(25_000));
  await chat.attach(pasted);
  chat.save();
  assert.ok(!session.items.has("chat-draft-pastes:library-large"));
  assert.deepEqual((await openTab({ search })).shown(), ["", pasted.name]);
});

for (const [change, make, kept] of [
  ["nothing", async () => {}, [""]],
  ["a question", (tab) => tab.type("first question"), ["first question", "first.txt"]],
  ["another file", (tab) => tab.attach(file("budget.pdf")), ["", "budget.pdf", "first.txt"]],
  ["a large paste", (tab) => tab.attach(createPastedTextFile("large paste ".repeat(25_000))), ["", "first.txt", createPastedTextFile("large paste ".repeat(25_000)).name]],
] as [string, (tab: Awaited<ReturnType<typeof openTab>>) => Promise<void>, string[]][]) {
  test(`after ${change} is added in a Library chat, opening the next file leaves that and New chat as they should be`, async () => {
    const tab = await withPrivateDraft();
    await tab.chatAbout(file("first.txt"));
    const search = tab.props.search;
    await make(tab);
    tab.save();
    await tab.chatAbout(file("second.txt"));
    assert.deepEqual(tab.shown(), ["", "second.txt"]);
    assert.deepEqual((await openTab({ search })).shown(), kept.sort());
    assert.deepEqual((await openTab()).shown(), PRIVATE);
  });
}

test("the page without an address shows the New chat without the Library chat's file", async () => {
  const tab = await withPrivateDraft();
  await tab.chatAbout(file("groceries.txt"));
  const { search } = tab.props;
  await tab.update({ search: {} });
  tab.save();
  assert.deepEqual(tab.shown(), PRIVATE);
  assert.deepEqual((await openTab()).shown(), PRIVATE);
  assert.deepEqual((await openTab({ search })).shown(), ["", "groceries.txt"]);
});

for (const share of [false, true]) {
  test(`a question typed in a Library chat is in New chat after another page, and stays when a second file is opened, sharing=${share}`, async () => {
    const tab = await openTab({ share });
    await tab.chatAbout(file("groceries.txt"));
    await tab.type("What do the berries cost?");
    tab.save();
    await tab.visitPage();
    await tab.newChat("nonce-2");
    const question = ["What do the berries cost?", "groceries.txt"];
    assert.deepEqual(tab.shown(), question);

    await tab.chatAbout(file("recipes.txt"));
    assert.deepEqual(tab.shown(), ["", "recipes.txt"]);
    await tab.type("How hot is the oven?");
    tab.save();
    const second = tab.props.search;
    await tab.chatAbout(file("lease.txt"));
    assert.deepEqual(tab.shown(), ["", "lease.txt"]);
    assert.deepEqual((await openTab({ share, search: second })).shown(), ["How hot is the oven?", "recipes.txt"]);
    assert.deepEqual((await openTab({ share })).shown(), question);
  });
}

for (const name of ["groceries.txt", "receipt.heic"]) {
  test(`${name} handed over and left untouched gives way to the next file`, async () => {
    const tab = await openTab();
    await tab.chatAbout(file(name));
    await tab.chatAbout(file("recipes.txt"));
    await tab.send();
    assert.deepEqual((await openTab()).shown(), [""]);
  });
}

test("Chat about this finds an unfinished New chat that this tab has not opened yet", async () => {
  const before = await openTab();
  await before.attach(file("lease.txt"));
  const tab = await openTab({ later: true });
  await tab.chatAbout(file("groceries.txt"));
  assert.deepEqual(tab.shown(), ["", "groceries.txt"]);
  assert.deepEqual((await openTab()).shown(), ["", "lease.txt"]);
});

test("Temporary starts a separate chat during the first attachment upload", async () => {
  const tab = await openTab();
  const token = reservePreStreamRun([tab.props.runtimeId]);
  assert.ok(token);
  try {
    await tab.press();
    assert.equal(tab.props.incognito, true);
    assert.notEqual(tab.props.search.new, "nonce-1");
  } finally {
    releasePreStreamRunReservation(token);
  }
});

test("text typed just before the button is not left behind, nor is what was saved of it", async () => {
  const tab = await withPrivateDraft();
  await tab.type("private question, and more");
  await tab.press();
  tab.save();
  assert.deepEqual([tab.props.text, stored()], ["private question, and more", []]);
});

test("pressing the button twice while the saved files are still being read stores them again", async () => {
  await withPrivateDraft();
  const before = stored().sort();
  let ready = () => {};
  databaseBusy = new Promise((resolve) => (ready = resolve));
  const tab = await openTab();
  await tab.press();
  await tab.press();
  ready();
  await tab.update();
  tab.save();
  assert.deepEqual([tab.props.incognito, tab.shown(), stored().sort()], [false, PRIVATE, before]);
});

test("turning on Temporary while the saved files are still being added shows each once", async () => {
  await withPrivateDraft();
  const tab = await openTab({ later: true });
  const finish = tab.readSlowly();
  await tab.update();
  await tab.press();
  finish();
  await tab.update();
  assert.deepEqual([tab.shown(), stored()], [PRIVATE, []]);
  for (const { file } of tab.props.attachments) assert.ok((await file.arrayBuffer()).byteLength > 0, "readable without its record");
});

for (const [leave, how] of [
  ["Temporary is turned off", (tab: Awaited<ReturnType<typeof openTab>>) => tab.press()],
  ["another page is opened", (tab: Awaited<ReturnType<typeof openTab>>) => tab.open({})],
] as const)
  test(`a file of a reopened temporary draft that is still being added when ${leave} is not stored`, async () => {
    const tab = await withPrivateDraft();
    await tab.press();
    await tab.attach(file("only while temporary.pdf"));
    const address = tab.props.search;
    await tab.newChat("nonce-2");
    written.length = 0;
    const finish = tab.readSlowly();
    await tab.back(address);
    await how(tab);
    finish();
    await tab.update();
    tab.save();
    assert.deepEqual(tab.shown(), leave.startsWith("Temporary") ? PRIVATE : [""]);
    assert.ok(!written.includes("only while temporary.pdf"));
    await tab.rebuild();
    assert.deepEqual(tab.shown(), leave.startsWith("Temporary") ? PRIVATE : [""], "and nothing else was lost");
  });

for (const [place, search, saved] of [
  ["another page or Compare", {}, undefined],
  ["an older chat", { thread: "old" }, "old"],
  ["New chat", { new: "nonce-2" }, undefined],
] as [string, Search, string | undefined][])
  test(`an unsent temporary chat waits in memory while ${place} is open`, async () => {
    const tab = await withPrivateDraft();
    await tab.press();
    const address = tab.props.search;
    written.length = 0;
    for (let visit = 0; visit < 2; visit++) {
      await tab.open(search, saved);
      tab.save();
      assert.deepEqual([tab.props.incognito, tab.shown()], [false, [""]]);
      await tab.back(address);
      assert.deepEqual([tab.props.incognito, tab.shown()], [true, PRIVATE]);
    }
    assert.deepEqual(written, [], "a visit never stores it, not even for a moment");
  });

test("rewrite Undo can update a saved chat without writing its former temporary draft", async () => {
  const drafts = await import(`../src/features/chat/utils/composer-draft.ts?tab=${++tabs}`);
  const menu = readSrc("components/assistant-ui/prompt-enhance-menu.tsx");
  const start = menu.indexOf("const saveDraft = useChatRuntimeStore");
  const callback = compiled(menu.slice(start, menu.indexOf("void runEnhance(", start)) + "\nreturn saveDraft;");
  const undo = (remoteId: string | null) => {
    const scope = {
      ...drafts,
      item: { remoteId }, newChatNonce: "nonce", shared: false,
      draftKey: drafts.composerDraftKey(remoteId ?? "__new__"),
      useChatRuntimeStore: { getState: () => ({ incognito: false }) },
    };
    return new Function(...Object.keys(scope), callback)(...Object.values(scope));
  };
  const unsent = undo(null);
  drafts.takeDraftIntoMemory("nonce");
  unsent("private");
  assert.deepEqual(stored(), []);
  drafts.endTemporaryDraft(drafts.temporaryDraftId("nonce"));
  drafts.writeComposerDraft(drafts.composerDraftKey("saved"), "rewritten");
  undo("saved")("original");
  assert.equal(local.getItem(drafts.composerDraftKey("saved")), "original");
});

test("going temporary during a read leaves a newer attachment in the other tab", async () => {
  const tab = await import(`../src/features/chat/utils/draft-files.ts?tab=${++tabs}`);
  const key = "chat-draft:__new__";
  const row = (savedAt: number, name: string) => ({ key, savedAt, files: [{ name, bytes: new ArrayBuffer(1) }] });
  rows.set(key, row(101, "mine.pdf"));
  const reading = tab.draftFiles(key);
  queueMicrotask(() => rows.set(key, row(102, "other.pdf")));
  const taken = tab.takeDraftFiles(key, "chat-draft:temporary-one");
  assert.equal((await reading)[0].name, "mine.pdf");
  assert.equal((await taken)[0].name, "mine.pdf");
  await tab.draftFiles(key);
  assert.equal(rows.get(key)?.files[0].name, "other.pdf");
});

test("two tabs saving attachments in the same millisecond get separate revisions", async () => {
  const open = () => import(`../src/features/chat/utils/draft-files.ts?tab=${++tabs}`);
  const [a, b] = await Promise.all([open(), open()]);
  const key = "chat-draft:__new__";
  const now = Date.now;
  try {
    Date.now = () => 101;
    await a.keepDraftFiles(key, [file("mine.pdf")]);
    await b.keepDraftFiles(key, [file("other.pdf")]);
    await a.takeDraftFiles(key, "chat-draft:temporary-one");
    await a.draftFiles(key);
    assert.equal(rows.get(key)?.files[0].name, "other.pdf");
  } finally {
    Date.now = now;
  }
});

test("what another tab saved for New chat stays saved", async () => {
  const [mine, other] = [await withPrivateDraft(), await openTab()];
  await other.type("the other tab's question");
  await other.attach(file("other.pdf"));
  other.save();
  await mine.press();
  assert.deepEqual(stored().filter((value) => !isPrivate(value)).sort(), ["other.pdf", "the other tab's question"]);
  assert.deepEqual(mine.shown(), PRIVATE);
});

for (const when of ["before", "after"])
  test(`turning Temporary off keeps what another tab saved ${when} it was turned on`, async () => {
    const [other, mine] = [await openTab(), await withPrivateDraft()];
    if (when === "after") await mine.press();
    await other.type("the other tab's question");
    await other.attach(file("other.pdf"));
    other.save();
    if (when === "before") await mine.press();
    const address = mine.props.search;
    await mine.press();
    mine.save();
    const theirs = ["other.pdf", "the other tab's question"];
    assert.deepEqual([mine.props.incognito, mine.shown(), stored().sort()], [false, theirs, theirs]);
    await mine.open({ thread: "old" }, "old");
    await mine.back(address);
    assert.deepEqual([mine.props.incognito, mine.shown()], [true, PRIVATE]);
  });

test("turning Temporary off keeps a file another tab saved without any text", async () => {
  const [other, mine] = [await openTab(), await withPrivateDraft()];
  await mine.press();
  await other.attach(file("other.pdf"));
  await mine.press();
  mine.save();
  assert.deepEqual(stored().filter((value) => value.endsWith(".pdf")).sort(), ["other.pdf", "private.pdf"]);
});

const draftTab = (): Promise<typeof import("../src/features/chat/utils/draft-files.ts")> =>
  import(`../src/features/chat/utils/draft-files.ts?tab=${++tabs}`);
const sized = (name: string, size: number) =>
  Object.defineProperty(new File([name], name), "size", { value: size });
const MiB = 1024 * 1024;
const draftKey = "chat-draft:__new__";

test("the accepted video and the ordinary draft allowance survive in either order", async () => {
  const writer = await draftTab();
  for (const size of [200 * MiB - 1, 200 * MiB, 205 * MiB, 256 * MiB]) {
    const clip = sized("clip.mp4", size);
    const archive = sized("notes.zip", 200 * MiB);
    for (const files of [[clip, archive], [archive, clip]]) {
      await writer.keepDraftFiles(draftKey, files);
      const restored = await (await draftTab()).draftFiles(draftKey);
      assert.deepEqual(await Promise.all(restored.map((file) => file.text())), files.map((file) => file.name));
    }
  }
});

test("rejected files never consume space needed by a later attachment", async () => {
  const writer = await draftTab();
  const files = [
    sized("too-big.mp4", 256 * MiB + 1),
    sized("too-big.zip", 200 * MiB + 1),
    sized("clip.webm", 256 * MiB),
    sized("second.mp4", 201 * MiB),
    sized("notes.txt", 164),
  ];
  await writer.keepDraftFiles(draftKey, files);
  assert.deepEqual(stored(), ["clip.webm", "notes.txt"]);
});

test("quota failure retries without the video, reports it and retains the live draft", async () => {
  const writer = await draftTab();
  const files = [sized("clip.mp4", 205 * MiB), file("notes.txt")];
  const warnings: string[][] = [];
  const stop = writer.onDraftFilesNotSaved((names) => warnings.push(names));
  let attempts = 0;
  refuseWrite = (row) => {
    attempts++;
    return row.files.some(({ name }) => name === "clip.mp4");
  };
  writer.returnDraftFiles(draftKey, Promise.resolve(files));
  const live = await writer.draftFiles(draftKey);
  assert.deepEqual(live, files);
  assert.deepEqual(stored(), ["notes.txt"]);
  assert.deepEqual(warnings, [["clip.mp4"]]);
  assert.equal(attempts, 2, "quota errors should not allocate a second copy of the video");
  assert.ok(await writer.savedFilesAreOurs(draftKey));
  assert.deepEqual((await (await draftTab()).draftFiles(draftKey)).map((file) => file.name), ["notes.txt"]);
  stop();
});

test("quota failure never saves a partial queue or reports it as a draft", async () => {
  const writer = await draftTab();
  const warnings: string[][] = [];
  const stop = writer.onDraftFilesNotSaved((names) => warnings.push(names));
  refuseWrite = (row) => row.files.some(({ name }) => name === "clip.mp4");
  await writer.keepDraftFiles("queued:one", [sized("clip.mp4", 205 * MiB), file("metadata")]);
  assert.deepEqual(stored(), []);
  assert.deepEqual(warnings, []);
  stop();
});

test("if even the smaller draft fails, report all files and leave the last saved row intact", async () => {
  const writer = await draftTab();
  await writer.keepDraftFiles(draftKey, [file("saved.txt")]);
  const warnings: string[][] = [];
  const stop = writer.onDraftFilesNotSaved((names) => warnings.push(names));
  refuseWrite = () => true;
  await writer.keepDraftFiles(draftKey, [sized("clip.mp4", 256 * MiB), file("notes.txt")]);
  assert.deepEqual(stored(), ["saved.txt"]);
  assert.deepEqual(warnings, [["clip.mp4", "notes.txt"]]);
  stop();
});

test("turning Temporary off restores a file shared by both tabs just once", async () => {
  const mine = await openTab();
  await mine.attach(file("first.pdf"));
  const other = await openTab();
  await other.update();
  assert.deepEqual(other.shown(), ["", "first.pdf"]);
  await other.attach(file("second.pdf"));
  await mine.press();
  await mine.press();
  mine.save();
  assert.deepEqual([mine.shown(), stored()], [["", "first.pdf", "second.pdf"], ["first.pdf", "second.pdf"]]);
});

test("returning files from Temporary includes another tab's edit during the copy", async () => {
  const open = () => import(`../src/features/chat/utils/draft-files.ts?tab=${++tabs}`);
  const [a, b] = await Promise.all([open(), open()]);
  const key = "chat-draft:__new__";
  const other = file("b.pdf");
  await b.keepDraftFiles(key, [other]);
  const copy = other.arrayBuffer.bind(other);
  other.arrayBuffer = async () => {
    other.arrayBuffer = copy;
    await b.keepDraftFiles(key, [other, file("c.pdf")]);
    return copy();
  };
  a.returnDraftFiles(key, Promise.resolve([file("a.pdf")]));
  const shown = await a.draftFiles(key);
  await a.keepDraftFiles(key, shown);
  const expected = ["b.pdf", "c.pdf", "a.pdf"];
  assert.deepEqual(shown.map((f: File) => f.name), expected);
  assert.deepEqual(stored(), expected);
});

test("two different files with the same name, size and modification time survive the merge", async () => {
  const [mine, other] = [await openTab(), await openTab()];
  await mine.attach(file("scan.pdf"));
  await mine.press();
  await other.attach(new File(["y"], "scan.pdf", { lastModified: 1 }));
  await mine.press();
  const files = mine.props.attachments.map(({ file }) => file.text());
  assert.deepEqual((await Promise.all(files)).sort(), ["x", "y"]);
});

test("turning Temporary off shows a file another tab saved when this one had none", async () => {
  const [other, mine] = [await openTab(), await openTab()];
  await mine.type("private question");
  mine.save();
  await mine.press();
  await other.attach(file("other.pdf"));
  await mine.press();
  assert.deepEqual(mine.shown(), ["other.pdf", "private question"]);
  await mine.attach(file("added.txt"));
  mine.save();
  assert.deepEqual(stored().sort(), ["added.txt", "other.pdf", "private question"]);
});

test("turning Temporary off after sharing was turned on keeps the draft another tab shares", async () => {
  const [other, mine] = [await openTab({ share: true }), await withPrivateDraft()];
  await mine.press();
  await mine.update({ share: true });
  const address = mine.props.search;
  await mine.newChat("nonce-2");
  await mine.back(address);
  await other.type("shared elsewhere");
  other.save();
  await mine.press();
  mine.save();
  assert.deepEqual([mine.props.incognito, mine.shown(), stored()], [false, ["shared elsewhere"], ["shared elsewhere"]]);
});

test("a draft another tab has sent since is not waited for", async () => {
  const [other, mine] = [await openTab(), await withPrivateDraft()];
  await other.type("the other tab's question");
  other.save();
  await mine.press();
  await other.type("");
  other.save();
  await mine.press();
  assert.deepEqual([mine.props.incognito, mine.shown()], [false, PRIVATE]);
});

for (const search of [{ new: "nonce-1" }, {}] as Search[])
  test(`a draft shared across chats keeps its file when Temporary is turned on and off, address=${search.new}`, async () => {
    const tab = await withPrivateDraft({ share: true, search });
    const before = stored().sort();
    await tab.press();
    assert.deepEqual(tab.shown(), [""]);
    await tab.press();
    tab.save();
    assert.deepEqual([tab.shown(), stored().sort()], [PRIVATE, before]);
  });

test("a file only the python tool can open leaves the box with a notice, and is back when Temporary is off", async () => {
  const tab = await withPrivateDraft();
  const zip = file("private.zip");
  (accept as { markToolOnlyFile?: (file: File) => void }).markToolOnlyFile?.(zip);
  await tab.attach(zip);
  await tab.press();
  assert.deepEqual(tab.shown(), PRIVATE);
  assert.equal(tab.notices.length, 1);
  assert.match(tab.notices[0]!, /Temporary chats save no files.*private\.zip/);
  await tab.press();
  assert.deepEqual(tab.shown(), [...PRIVATE, "private.zip"].sort());
});

test("turning Temporary off next to a newer New chat draft loses neither", async () => {
  const tab = await withPrivateDraft();
  await tab.press();
  const address = tab.props.search;
  await tab.open({ new: "nonce-2" });
  await tab.type("newer");
  tab.save();
  await tab.back(address);
  await tab.press();
  assert.deepEqual([tab.props.incognito, tab.shown(), stored()], [false, ["newer"], ["newer"]]);
  await tab.back(address);
  assert.deepEqual([tab.props.incognito, tab.shown()], [true, PRIVATE]);
});

test("Back and Forward between a temporary chat and New chat show each as it was", async () => {
  const tab = await withPrivateDraft();
  await tab.press();
  const [temporary, ordinary] = [tab.props.search, { new: "nonce-2" }];
  await tab.open(ordinary);
  await tab.type("ordinary");
  tab.save();
  for (let round = 0; round < 2; round++) {
    await tab.back(temporary);
    assert.deepEqual([tab.props.incognito, tab.shown()], [true, PRIVATE]);
    await tab.back(ordinary);
    assert.deepEqual([tab.props.incognito, tab.shown()], [false, ["ordinary"]]);
  }
  assert.deepEqual(stored(), ["ordinary"]);
});

for (const byDefault of [true, false])
  test(`every way back shows each new chat as it was, temporary by default=${byDefault}`, async () => {
    const tab = await openTab({ byDefault, search: { new: "by hand" } });
    await tab.update({ incognito: byDefault });
    if (byDefault) await tab.press();
    await tab.newChat("opened as temporary", true);
    await tab.newChat("remembered", true);
    await tab.press();
    const remembered = tab.props.search.new!;
    await tab.press();
    const was: [string, boolean][] = [["by hand", false], ["opened as temporary", true], [remembered, true], ["opened as ordinary", false]];
    await tab.newChat("opened as ordinary", false);
    await tab.type("ordinary");
    tab.save();
    for (const [from] of was) {
      for (const [to, temporary] of was) {
        await tab.back({ new: from });
        await tab.back({ new: to });
        assert.equal(tab.props.incognito, temporary, `${from} to ${to}`);
        await tab.visitPage();
        assert.equal(tab.props.incognito, temporary, `${to} after another page`);
        assert.equal(tab.props.text, temporary ? "" : "ordinary");
      }
    }
  });

test("a sent temporary chat leaves the ordinary one next to it ordinary, and stays saved once it is", async () => {
  const tab = await openTab();
  await tab.newChat("nonce-2", true);
  const save = tab.sent("sent");
  for (let round = 0; round < 2; round++) {
    await tab.back({ new: "nonce-1" });
    assert.equal(tab.props.incognito, false);
    await tab.back({ new: "nonce-2" });
    assert.equal(tab.props.incognito, true);
  }
  save();
  await tab.visitPage();
  assert.equal(tab.props.incognito, false);
});

test("Back from an unsent temporary chat to the first page starts it as new chats do", async () => {
  for (const byDefault of [true, false]) {
    const tab = await openTab({ byDefault, search: {} });
    await tab.newChat("nonce-2", true);
    await tab.back({});
    assert.equal(tab.props.incognito, byDefault);
  }
});

test("sharing turned on while Temporary is on does not share the private draft", async () => {
  const tab = await withPrivateDraft();
  await tab.press();
  await tab.update({ share: true });
  tab.save();
  assert.deepEqual([tab.shown(), stored()], [PRIVATE, []]);
  await tab.press();
  assert.deepEqual(tab.shown(), PRIVATE);
});

test("a follow-up typed while the first temporary message is sent stays, and New chat is empty", async () => {
  const tab = await withPrivateDraft();
  await tab.press();
  written.length = 0;
  await tab.send();
  await tab.type("private follow-up");
  tab.sent("local-new");
  await tab.update({ remoteId: "local-new" });
  assert.deepEqual(tab.shown(), ["private follow-up"]);
  await tab.rebuild();
  assert.deepEqual(tab.shown(), ["private follow-up"]);
  await tab.open({ new: "nonce-2" });
  tab.save();
  assert.deepEqual([tab.props.incognito, tab.shown(), written], [false, [""], []]);
});

test("in a chat with messages the button starts a clean one and leaves the New chat draft alone", async () => {
  const tab = await withPrivateDraft();
  const before = stored().sort();
  await tab.open({ thread: "old" }, "old");
  await tab.press();
  assert.ok(tab.props.search.new && tab.props.search.new !== "nonce-1");
  assert.deepEqual([tab.props.incognito, stored().sort()], [true, before]);
});

test("an archive, a document without text and a scanned PDF are known as files only the python tool can open", async () => {
  const { addWhileReading, dropReading } = loadWithStubs<Record<string, unknown>>(new URL("../src/features/chat/add-while-reading.ts", import.meta.url), {
    sonner: { toast: { error() {}, warning() {} } },
    "./attachment-failure": { failedAttachment: () => assert.fail("refused") },
    "./attachment-length": { noteAttachmentLength() {} },
  });
  let incognito = false;
  const scope: Record<string, unknown> = {
    ...accept,
    addWhileReading,
    dropReading,
    text: "",
    noText: Object.assign(new Error("no text"), { name: "NoDocumentTextError" }),
    useChatRuntimeStore: { getState: () => ({ incognito }) },
    pythonToolRunsInStudio: () => true,
    pythonToolOpensAttachments: () => true,
    getDocumentAttachmentSizeError: () => null,
    getPdfAttachmentTextError: () => null,
    pdfPassword: async () => undefined,
    extractPdfAttachmentText: async (scanned: File) => (scanned.name === "text.pdf" ? "text" : ""),
    translate: (key: string) => key,
    uploadChatAttachmentOriginal: async () => ({}),
    reuseStagedUpload: () => true,
    toolOnlyPlaceholder: String,
    documentText: () => ({}),
    toast: { error: (reason: string) => assert.fail(reason) },
  };
  const adapters = ["PDFAttachmentAdapter", "ServerDocumentAttachmentAdapter", "ToolOnlyAttachmentAdapter"];
  const code = ["const MAX_TOOL_ONLY_ATTACHMENT_BYTES", ...adapters.map((name) => `class ${name} `)]
    .map((from, index) => slice(provider, from, index ? "\n}\n" : ";\n"))
    .join("\n")
    .replace('import("./server-document").then((m) => m.extractServerDocumentText(file))', "Promise.reject(noText)")
    .replace("SERVER_DOCUMENT_ATTACHMENT_EXTENSIONS", '""');
  const [Pdf, Server, ToolOnly] = new Function(...Object.keys(scope), `${compiled(code)}; return [${adapters}];`)(...Object.values(scope));
  for (const [Adapter, name, only] of [
    [Pdf, "scan.pdf", true],
    [Pdf, "text.pdf", false],
    [Server, "empty.epub", true],
    [ToolOnly, "data.zip", true],
  ]) {
    const added = file(name);
    let last;
    for await (const attachment of new Adapter().add({ file: added })) last = attachment;
    assert.equal(last.status.type, "requires-action");
    assert.equal(accept.isToolOnlyFile(added), only, name);
  }
  const zip = new ToolOnly();
  const { value } = await zip.add({ file: file("data.zip") }).next();
  incognito = true;
  assert.equal((await zip.send(value)).original, undefined, "sent as the button is pressed, it is not uploaded");
});

test("a temporary draft is known by its id and its key, also when its address holds a colon", async () => {
  const drafts = await import("../src/features/chat/utils/composer-draft.ts");
  for (const nonce of ["n1", "nonce:1", "a:b:c"]) {
    const id = `temporary-${nonce}`;
    for (const name of [id, drafts.composerDraftKey(id)]) assert.equal(drafts.isTemporaryDraft(name), true, name);
  }
  for (const id of ["__new__", "saved-chat", "query-temporary-1"]) {
    for (const name of [id, drafts.composerDraftKey(id)]) assert.equal(drafts.isTemporaryDraft(name), false, name);
  }
});

for (const existing of [false, true]) {
  test(`sharing from another chat keeps the adopted files (existing=${existing})`, async () => {
    const tab = `?tab=${++tabs}`;
    const drafts = await import(`../src/features/chat/utils/composer-draft.ts${tab}`);
    const files = await import(`../src/features/chat/utils/draft-files.ts${tab}`);
    const from = drafts.composerDraftKey("saved");
    const shared = drafts.composerDraftKey("", true);
    if (existing) await files.keepDraftFiles(shared, [file("first.pdf")]);
    drafts.stageComposerDraft(from, "Review this");
    drafts.flushComposerDraft(from, "Review this");
    await files.keepDraftFiles(from, [file("brief.pdf")]);
    assert.equal(drafts.adoptCurrentDraft(), true);
    const expected = existing ? ["first.pdf", "brief.pdf"] : ["brief.pdf"];
    assert.deepEqual((await files.draftFiles(shared)).map((f: File) => f.name), expected);
    assert.deepEqual(rows.get(shared)?.files.map((f) => f.name), expected);
    assert.equal(rows.has(from), false);
    assert.deepEqual(await files.draftFiles(from), []);
    assert.equal(drafts.latestDraft(shared), "Review this");
  });
}

test("sharing keeps the first chat's files when one is too large for the shared draft", async () => {
  const tab = `?tab=${++tabs}`;
  const drafts = await import(`../src/features/chat/utils/composer-draft.ts${tab}`);
  const files = await import(`../src/features/chat/utils/draft-files.ts${tab}`);
  const from = drafts.composerDraftKey("saved");
  const shared = drafts.composerDraftKey("", true);
  await files.keepDraftFiles(shared, [file("first.pdf")]);
  drafts.stageComposerDraft(from, "Review this");
  await files.keepDraftFiles(from, [Object.defineProperty(file("archive.zip"), "size", { value: 200 * 1024 * 1024 })]);
  assert.equal(drafts.adoptCurrentDraft(), true);
  assert.deepEqual((await files.draftFiles(shared)).map((f: File) => f.name), ["first.pdf", "archive.zip"]);
  assert.deepEqual(rows.get(shared)?.files.map((f) => f.name), ["first.pdf"]);
  assert.deepEqual(rows.get(from)?.files.map((f) => f.name), ["archive.zip"]);
});

for (const tooLarge of [true, false]) {
  test(`Memory off stays with the first chat only while its files do, tooLarge=${tooLarge}`, async () => {
    const tab = `?tab=${++tabs}`;
    const drafts = await import(`../src/features/chat/utils/composer-draft.ts${tab}`);
    const files = await import(`../src/features/chat/utils/draft-files.ts${tab}`);
    const from = drafts.composerDraftKey(drafts.NEW_CHAT_DRAFT_ID);
    const shared = drafts.composerDraftKey("", true);
    const picked = file("private.zip");
    if (tooLarge) Object.defineProperty(picked, "size", { value: 200 * 1024 * 1024 });
    await files.keepDraftFiles(shared, [file("first.pdf")]);
    drafts.keepDraftMemoryOff(from, true);
    drafts.stageComposerDraft(from, "Private");
    drafts.flushComposerDraft(from, "Private");
    await files.keepDraftFiles(from, [picked]);
    assert.equal(drafts.adoptCurrentDraft(), true);
    await files.draftFiles(from);
    await new Promise(setImmediate);
    const reopened = await import(`../src/features/chat/utils/composer-draft.ts?tab=${++tabs}`);
    assert.equal(rows.has(from), tooLarge);
    assert.equal(reopened.draftMemoryIsOff(from), tooLarge);
    assert.equal(reopened.draftMemoryIsOff(shared), true);
  });
}

test("sharing a draft with Memory on is not turned off by an old choice without files", async () => {
  const tab = `?tab=${++tabs}`;
  const drafts = await import(`../src/features/chat/utils/composer-draft.ts${tab}`);
  const files = await import(`../src/features/chat/utils/draft-files.ts${tab}`);
  const from = drafts.composerDraftKey("saved");
  const shared = drafts.composerDraftKey("", true);
  drafts.keepDraftMemoryOff(shared, true);
  drafts.stageComposerDraft(from, "Review this");
  await files.keepDraftFiles(from, [file("brief.pdf")]);
  assert.equal(drafts.adoptCurrentDraft(), true);
  await files.draftFiles(shared);
  await new Promise(setImmediate);
  assert.equal(drafts.draftMemoryIsOff(shared), false);
});

for (const place of ["shared", "first chat"]) {
  for (const during of [false, true]) {
    test(`a photo of the ${place} edited while files move keeps the edit, during the copy=${during}`, async () => {
      const tab = `?tab=${++tabs}`;
      const drafts = await import(`../src/features/chat/utils/composer-draft.ts${tab}`);
      const files = await import(`../src/features/chat/utils/draft-files.ts${tab}`);
      const from = drafts.composerDraftKey("saved");
      const shared = drafts.composerDraftKey("", true);
      const [photo, edited, other] = [file("photo.heic"), file("photo.png"), file("other.pdf")];
      const inShared = place === "shared";
      await files.keepDraftFiles(shared, [inShared ? photo : other]);
      drafts.stageComposerDraft(from, "Review this");
      await files.keepDraftFiles(from, [inShared ? other : photo]);
      let finish = () => {};
      databaseBusy = new Promise((resolve) => (finish = resolve));
      assert.equal(drafts.adoptCurrentDraft(), true);
      if (during) await new Promise(setImmediate);
      const replacing = files.replaceDraftFile(photo, edited);
      finish();
      databaseBusy = undefined;
      await replacing;
      const expected = inShared ? ["photo.png", "other.pdf"] : ["other.pdf", "photo.png"];
      assert.deepEqual((await files.draftFiles(shared)).map((f: File) => f.name), expected);
      await files.draftFiles(from);
      await new Promise(setImmediate);
      assert.deepEqual(rows.get(shared)?.files.map((f) => f.name), expected);
      assert.equal(rows.has(from), false);
    });
  }
}

for (const retry of [false, true]) {
  test(`a source photo edited during the write stays private, retry=${retry}`, async () => {
    const tab = `?tab=${++tabs}`;
    const drafts = await import(`../src/features/chat/utils/composer-draft.ts${tab}`);
    const files = await import(`../src/features/chat/utils/draft-files.ts${tab}`);
    const from = drafts.composerDraftKey(drafts.NEW_CHAT_DRAFT_ID);
    const shared = drafts.composerDraftKey("", true);
    await files.draftFiles(shared);
    const photo = file("photo.jpg");
    drafts.keepDraftMemoryOff(from, true);
    drafts.stageComposerDraft(from, "Private");
    await files.keepDraftFiles(from, [photo]);
    if (retry) {
      await files.keepDraftFiles(shared, [photo]);
      files.forgetDraftFiles(shared);
      assert.notEqual((await files.draftFiles(shared))[0], photo);
    }
    let editing: Promise<boolean> | undefined;
    rows.set = (key, row) => {
      Reflect.deleteProperty(rows, "set");
      editing = files.replaceDraftFile(photo, file("edited.png"));
      return rows.set(key, row);
    };
    assert.equal(drafts.adoptCurrentDraft(), true);
    await files.draftFiles(from);
    assert.equal(await editing, true);
    assert.deepEqual(rows.get(from)?.files.map((f) => f.name), ["edited.png"]);
    const reopened = await import(`../src/features/chat/utils/composer-draft.ts?tab=${++tabs}`);
    assert.equal(reopened.draftMemoryIsOff(from), true);
  });
}

test("the first chat keeps its file when another tab saves over the shared copy", async () => {
  const tab = `?tab=${++tabs}`;
  const drafts = await import(`../src/features/chat/utils/composer-draft.ts${tab}`);
  const files = await import(`../src/features/chat/utils/draft-files.ts${tab}`);
  const from = drafts.composerDraftKey("saved");
  const shared = drafts.composerDraftKey("", true);
  await files.keepDraftFiles(shared, [file("first.pdf")]);
  drafts.stageComposerDraft(from, "Review this");
  await files.keepDraftFiles(from, [file("brief.pdf")]);
  rows.set = (key, row) => {
    Map.prototype.set.call(rows, key, row);
    if (key === shared) {
      Reflect.deleteProperty(rows, "set");
      const theirs = { ...row, revision: "other tab", files: [row.files[0], { name: "other.pdf" }] };
      rows.set(key, theirs);
    }
    return rows;
  };
  assert.equal(drafts.adoptCurrentDraft(), true);
  await files.draftFiles(from);
  await new Promise(setImmediate);
  assert.deepEqual(rows.get(shared)?.files.map((f) => f.name), ["first.pdf", "other.pdf"]);
  assert.deepEqual(rows.get(from)?.files.map((f) => f.name), ["brief.pdf"]);
});

for (const when of ["first", "together", "last"]) {
  test(`a private file another tab shares keeps Memory off, private copy finishes ${when}`, async () => {
    const open = async () => {
      const tab = `?tab=${++tabs}`;
      return {
        drafts: await import(`../src/features/chat/utils/composer-draft.ts${tab}`),
        files: await import(`../src/features/chat/utils/draft-files.ts${tab}`),
      };
    };
    const [mine, other] = [await open(), await open()];
    const shared = mine.drafts.composerDraftKey("", true);
    const [from, theirs] = ["saved", "private"].map((id) => mine.drafts.composerDraftKey(id));
    assert.equal(mine.drafts.draftMemoryIsOff(shared), false);
    await mine.files.draftFiles(shared);
    mine.drafts.stageComposerDraft(from, "Review this");
    await mine.files.keepDraftFiles(from, [file("brief.pdf")]);
    other.drafts.keepDraftMemoryOff(theirs, true);
    other.drafts.stageComposerDraft(theirs, when === "last" ? "Review this" : "Private");
    await other.files.keepDraftFiles(theirs, [file("private.pdf")]);
    let resume = () => {};
    if (when === "last") {
      other.files.forgetDraftFiles(theirs);
      databaseBusy = new Promise((resolve) => (resume = resolve));
    }
    assert.equal(other.drafts.adoptCurrentDraft(), true);
    databaseBusy = undefined;
    if (when === "first") await other.files.draftFiles(shared);
    assert.equal(mine.drafts.adoptCurrentDraft(), true);
    if (when === "last") {
      await mine.files.draftFiles(shared);
      await new Promise(setImmediate);
      resume();
    }
    await Promise.all([mine, other].map(({ files }) => files.draftFiles(shared)));
    for (let i = 0; i < 5; i++) await new Promise(setImmediate);
    const reopened = await open();
    const saved = (await reopened.files.draftFiles(shared)).map((f: File) => f.name).sort();
    assert.deepEqual(saved, ["brief.pdf", "private.pdf"]);
    assert.equal(reopened.drafts.draftMemoryIsOff(shared), true);
    if (when === "first") assert.equal(mine.drafts.draftMemoryIsOff(shared), true);
  });
}

test("Send waits for files moving into a shared draft that was read before", async () => {
  const tab = `?tab=${++tabs}`;
  const drafts = await import(`../src/features/chat/utils/composer-draft.ts${tab}`);
  const files = await import(`../src/features/chat/utils/draft-files.ts${tab}`);
  const from = drafts.composerDraftKey("saved");
  const shared = drafts.composerDraftKey("", true);
  await files.draftFiles(shared);
  drafts.stageComposerDraft(from, "Review this");
  await files.keepDraftFiles(from, [file("brief.pdf")]);
  assert.equal(files.draftFilesRead(shared), true);
  assert.equal(drafts.adoptCurrentDraft(), true);
  assert.equal(files.draftFilesRead(shared), false);
  const first = files.draftFiles(shared);
  const next = drafts.composerDraftKey("next");
  let resume = () => {};
  files.returnDraftFiles(next, new Promise<File[]>((resolve) => (resume = () => resolve([file("next.pdf")]))));
  drafts.stageComposerDraft(next, "Second draft");
  assert.equal(drafts.adoptCurrentDraft(), true);
  await first;
  await new Promise(setImmediate);
  assert.equal(files.draftFilesRead(shared), false);
  resume();
  await files.draftFiles(shared);
  await new Promise(setImmediate);
  assert.equal(files.draftFilesRead(shared), true);
});
