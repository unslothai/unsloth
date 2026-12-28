// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import * as guards from "../src/features/chat/utils/composer-send-guard.ts";

const source = readSrc("components/assistant-ui/thread.tsx");
const start = source.lastIndexOf(
  "  const detached = useInDetachedChat();",
  source.indexOf("  const draftThreadId ="),
);
const end = source.indexOf("  // react-textarea-autosize re-measures", start);
assert.ok(start >= 0 && end > start);
const inputStart = source.indexOf("      const composer = aui.composer();", source.indexOf("  const setComposerText = useCallback("));
const inputEnd = source.indexOf("    },", inputStart);
assert.ok(inputStart >= 0 && inputEnd > inputStart);
const code = ts.transpileModule(
  `return function render(props) {
  const referenceThreadId = props.threadId;
  const settingsBlocked = props.inactive === true;
  const threadListItemId = props.runtimeId;
  const composerIdentity = props.runtimeId;
  const requestedThread = props.requested ?? props.runtimeId;
  const threadListItemRemoteId = props.remoteId;
  const composerText = props.text;
  const composerAttachmentSignature = props.attachments.map(a => a.id).join(',');
  const useChatRuntimeStore = select => select({incognito: props.incognito});
  const useInDetachedChat = () => props.sideChat === true;
  const useInSplitPane = () => props.split === true;
  const useChatPreferencesStore = select => select({shareComposerDraft: props.share});
  const NewChatDraftIdContext = null;
  const NewChatNonceContext = null;
  const SplitDraftHiddenContext = {};
  const useContext = context => context === SplitDraftHiddenContext ? props.hidden : props.nonce;
  const justSentRef = useRef(null), draftKeyRef = useRef(null), imeSessionOpenRef = useRef(false);
  const setIsWritingExpanded = () => {};
  ${source.slice(start, end)}
  return {send() { armJustSent(props.text); clearStoredDraft(); aui.composer().setText(''); }, input(value) { const nativeEvent = undefined; ${source.slice(inputStart, inputEnd)} }};
}`,
  { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
).outputText;

type Attachment = { id: string; file: { paste: string } };
type Props = {
  threadId: string | null;
  runtimeId: string;
  remoteId: string | undefined;
  nonce: string | undefined;
  incognito: boolean;
  sideChat?: boolean;
  split?: boolean;
  inactive?: boolean;
  hidden?: boolean;
  share: boolean;
  temporaryThread?: boolean;
  text: string;
  attachments: Attachment[];
};
type Effect = { deps: unknown[]; cleanup?: () => void };

const pasteOwners = new WeakMap<object, string>();

async function harness(
  initial: Partial<Props> = {},
  seed: (drafts: typeof import("../src/features/chat/utils/composer-draft.ts")) => void = () => {},
) {
  installLocalStorageFake();
  const session = new Map<string, string>();
  Object.assign(globalThis.window, {
    sessionStorage: {
      getItem: (key: string) => session.get(key) ?? null,
      setItem: (key: string, value: string) => void session.set(key, value),
      removeItem: (key: string) => void session.delete(key),
    },
  });
  const temporary = new Map<string, string>();
  const drafts = await import(
    `../src/features/chat/utils/composer-draft.ts?lifecycle=${Math.random()}`
  );
  seed(drafts);
  const props: Props = {
    threadId: null,
    runtimeId: "local-new",
    remoteId: undefined,
    nonce: "nonce-1",
    incognito: false,
    share: false,
    text: "",
    attachments: [],
    ...initial,
  };
  const slots: unknown[] = [];
  const timers = new Map<number, () => void>();
  let cursor = 0,
    nextTimer = 0,
    attachmentId = 0;
  let dirty = false;
  let heldSendDrops = 0;
  let effects: Array<{ slot: Effect; setup: () => void | (() => void) }> = [];
  const composer = {
    getState: () => ({
      isEditing: true,
      text: props.text,
      attachments: props.attachments,
    }),
    setText(text: string) {
      dirty ||= props.text !== text;
      props.text = text;
    },
    async addAttachment(file: Attachment["file"]) {
      props.attachments = [
        ...props.attachments,
        { id: String(++attachmentId), file },
      ];
      dirty = true;
    },
    async clearAttachments() {
      props.attachments = [];
      dirty = true;
    },
    attachment: ({ id }: { id: string }) => ({
      async remove() {
        props.attachments = props.attachments.filter((a) => a.id !== id);
        dirty = true;
      },
    }),
  };
  const deps = {
    ...drafts,
    ...guards,
    pasteOwners,
    isTextReplacement: () => false,
    isDeliberateWrite: () => false,
    isCompositionWrite: () => false,
    flushResourcesSync: (fn: () => void) => fn(),
    INCOGNITO_DRAFT_SCOPE: "\0incognito",
    temporaryQueryDraft: (key: string) => temporary.get(key) ?? "",
    clearTemporaryQueryDraft: (key: string | null) => key && temporary.delete(key),
    draftQueryId: null,
    draftPasteOf: (file?: Attachment["file"]) => file?.paste,
    createPastedTextFile: (paste: string) => ({ paste }),
    keepDraftFiles: () => Promise.resolve(),
    useDraftFiles: () => {},
    setDraftFilesRestoring: () => {},
    cancelHeldSend: () => void heldSendDrops++,
    isThreadIncognito: () => props.temporaryThread === true,
    aui: {
      composer: () => composer,
      threadListItem: () => ({
        getState: () => ({ remoteId: props.remoteId }),
      }),
    },
    useRef(value: unknown) {
      const i = cursor++;
      slots[i] ??= { current: value };
      return slots[i];
    },
    useState(value: unknown) {
      const i = cursor++;
      if (!(i in slots))
        slots[i] = typeof value === "function" ? value() : value;
      return [
        slots[i],
        (next: unknown) => {
          slots[i] = next;
          dirty = true;
        },
      ];
    },
    useCallback(fn: unknown) {
      cursor++;
      return fn;
    },
    useEffect(setup: () => void | (() => void), next: unknown[]) {
      const i = cursor++;
      const previous = slots[i] as Effect | undefined;
      if (
        previous &&
        next.every((value, j) => Object.is(value, previous.deps[j]))
      )
        return;
      const slot = { deps: next, cleanup: previous?.cleanup };
      slots[i] = slot;
      effects.push({ slot, setup });
    },
    setTimeout(fn: () => void) {
      timers.set(++nextTimer, fn);
      return nextTimer;
    },
    clearTimeout(id: number) {
      timers.delete(id);
    },
  };
  const render = new Function(...Object.keys(deps), code)(
    ...Object.values(deps),
  );
  let actions: { send: () => void; input: (value: string) => boolean };
  async function update(changes: Partial<Props> = {}) {
    if (changes.share && !props.share) drafts.adoptCurrentDraft();
    Object.assign(props, changes);
    for (let pass = 0; pass < 30; pass++) {
      dirty = false;
      cursor = 0;
      effects = [];
      actions = render({ ...props });
      // Commit cleanups before setups, including the pending debounce flush.
      for (const { slot } of effects) slot.cleanup?.();
      for (const { slot, setup } of effects)
        slot.cleanup = setup() || undefined;
      await Promise.resolve();
      await Promise.resolve();
      if (!dirty) return;
    }
    assert.fail("draft effects did not settle");
  }
  await update();
  return {
    props,
    drafts,
    session,
    temporary,
    heldSendDrops: () => heldSendDrops,
    update,
    async type(text: string) {
      await update({ text });
    },
    async paste(text: string) {
      await composer.addAttachment({ paste: text });
      await update();
    },
    async send() {
      actions.send();
      await update({ attachments: [] });
    },
    async delayedInput(value: string) {
      const accepted = actions.input(value);
      await update();
      return accepted;
    },
    flush() {
      for (const fn of [...timers.values()]) fn();
      timers.clear();
    },
    close() {
      for (const slot of slots) (slot as Effect | undefined)?.cleanup?.();
    },
  };
}

for (const flushed of [false, true]) {
  test(`first save preserves text and pastes, debounce flushed=${flushed}`, async (t) => {
    const h = await harness();
    t.after(h.close);
    await h.type("first message");
    await h.send();
    await h.type("follow-up");
    await h.paste("follow-up paste");
    if (flushed) h.flush();
    await h.update({ remoteId: "saved" });
    await h.update({ threadId: "saved" });
    assert.equal(h.props.text, "follow-up");
    assert.equal(h.props.attachments[0]?.file.paste, "follow-up paste");
    await h.update({
      threadId: "other",
      runtimeId: "other",
      remoteId: "other",
      nonce: undefined,
    });
    assert.equal(h.props.text, "");
    assert.equal(h.props.attachments.length, 0);
    await h.update({
      threadId: "saved",
      runtimeId: "local-new",
      remoteId: "saved",
    });
    assert.equal(h.props.text, "follow-up");
    assert.equal(h.props.attachments[0]?.file.paste, "follow-up paste");
    assert.equal(
      h.drafts.latestDraft(
        h.drafts.composerDraftKey(h.drafts.NEW_CHAT_DRAFT_ID),
      ),
      "",
    );
  });
}

test("a draft edited in Compare drops the send held for this one", async (t) => {
  const h = await harness({ share: true });
  t.after(h.close);
  await h.type("waiting for the transcript");
  h.drafts.publishDraft("waiting for the transcript", Symbol("compare"));
  await h.update();
  assert.equal(h.heldSendDrops(), 0);
  h.drafts.publishDraft("something else", Symbol("compare"));
  await h.update();
  assert.equal(h.props.text, "something else");
  assert.equal(h.heldSendDrops(), 1);
});

test("a cached composer cannot restore a paste removed in split view", async (t) => {
  const id = { threadId: "B", runtimeId: "B", remoteId: "B", nonce: undefined };
  const first = await harness(id);
  await first.paste("removed");
  first.close();
  const fresh = { id: "new", file: { paste: "just pasted" } };
  const next = await harness({ ...id, attachments: [...first.props.attachments, fresh] });
  t.after(next.close);
  assert.deepEqual(next.props.attachments, [fresh]);
});

test("closing a split flushes only the current shared draft before its timer fires", async () => {
  for (const newer of [null, "written elsewhere", ""]) {
    const h = await harness({ share: true, split: true, remoteId: "B", threadId: "B" });
    const key = h.drafts.composerDraftKey("B", true);
    await h.type("last edit");
    if (newer !== null) {
      h.drafts.publishDraft(newer, Symbol());
      h.drafts.writeComposerDraft(key, newer);
    }
    h.close();
    assert.equal(h.drafts.readComposerDraft(key) ?? "", newer ?? "last edit");
  }
});

test("a hidden split resumes the main pane's latest per-chat text and pastes", async (t) => {
  const h = await harness({ split: true, threadId: "B", remoteId: "B", runtimeId: "B" });
  t.after(h.close);
  await h.type("earlier");
  await h.paste("removed in main");
  await h.update({ hidden: true, inactive: true });
  const key = h.drafts.composerDraftKey("B");
  h.drafts.stageComposerDraft(key, "updated");
  h.drafts.writePasteDraft(h.drafts.composerPasteDraftKey("B"), ["added in main"]);
  h.flush();
  await h.update({ hidden: false });
  assert.equal(h.props.text, "updated");
  assert.deepEqual(h.props.attachments.map(({ file }) => file.paste), ["added in main"]);
  await h.update({ inactive: false });
  assert.equal(h.drafts.latestDraft(key), "updated");
});

test("refocusing a shared draft drops sent pastes and restores new ones once", async () => {
  const h = await harness({ share: true });
  await h.paste("first paste");
  await h.paste("first paste");
  await h.update({ inactive: true });
  const key = h.drafts.composerPasteDraftKey("other", true);
  h.drafts.writePasteDraft(key, ["first paste", "new paste"]);
  await h.update({ inactive: false });
  assert.deepEqual(h.props.attachments.map(({ file }) => file.paste), ["first paste", "new paste"]);
  await h.update({ inactive: true });
  h.drafts.writePasteDraft(key, []);
  await h.update({ inactive: false });
  assert.deepEqual(h.props.attachments, []);
  h.close();
});

test("enabling sharing in New chat adopts text and pastes before the debounce", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.type("new prompt");
  await h.paste("new paste");
  await h.update({ share: true });
  assert.equal(h.props.text, "new prompt");
  assert.equal(h.props.attachments[0]?.file.paste, "new paste");
  await h.update({
    threadId: "other",
    runtimeId: "other",
    remoteId: "other",
    nonce: undefined,
  });
  assert.equal(h.props.text, "new prompt");
  await h.send();
  await h.update({
    threadId: null,
    runtimeId: "local-new",
    remoteId: undefined,
    nonce: "nonce-1",
    share: false,
  });
  assert.equal(h.props.text, "");
  assert.equal(h.props.attachments.length, 0);
});

test("navigation before the runtime switch does not promote the outgoing New chat draft", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.update({ nonce: undefined });
  await h.type("unsent new chat");
  await h.paste("private to new chat");
  h.drafts.writeComposerDraft(
    h.drafts.composerDraftKey("existing"),
    "existing draft",
  );
  await h.update({ threadId: "existing" });
  assert.equal(h.props.text, "unsent new chat");
  await h.update({
    runtimeId: "existing",
    remoteId: "existing",
    text: "",
    attachments: [],
  });
  assert.equal(h.props.text, "existing draft");
  assert.equal(h.props.attachments.length, 0);
  assert.equal(
    h.drafts.latestDraft(h.drafts.composerDraftKey(h.drafts.NEW_CHAT_DRAFT_ID)),
    "unsent new chat",
  );
});

test("unsaved New chat navigation retains the common new-chat slot", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.type("old new chat");
  await h.paste("old paste");
  await h.update({ nonce: "nonce-2" });
  assert.equal(h.props.text, "old new chat");
  assert.equal(h.props.attachments[0]?.file.paste, "old paste");
});

test("a saved split keeps its draft when the main chat becomes temporary", async (t) => {
  const h = await harness({ threadId: "B", remoteId: "B", split: true });
  t.after(h.close);
  await h.type("unsent");
  await h.paste("attachment");
  await h.update({ incognito: true });
  assert.equal(h.props.text, "unsent");
  await h.update({ incognito: false });
  assert.equal(h.props.text, "unsent");
  assert.equal(h.props.attachments[0]?.file.paste, "attachment");
});

test("a temporary chat never promotes its draft into a saved chat", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.update({ incognito: true });
  await h.type("temporary");
  await h.paste("temporary paste");
  await h.update({ incognito: false, threadId: "saved", remoteId: "saved" });
  assert.equal(h.props.text, "");
  assert.equal(h.props.attachments.length, 0);
});

test("a temporary chat saved to history keeps its next message, one that is left does not", async (t) => {
  for (const temporaryThread of [false, true]) {
    const h = await harness({ incognito: true, threadId: "sent", remoteId: "sent" });
    t.after(h.close);
    await h.type("next");
    await h.paste("next paste");
    await h.update({ incognito: false, temporaryThread });
    const kept = temporaryThread ? ["", [], "", []] : ["next", ["next paste"], "next", ["next paste"]];
    const { latestDraft, latestPasteDraft, composerDraftKey, composerPasteDraftKey } = h.drafts;
    const stored = [latestDraft(composerDraftKey("sent")), latestPasteDraft(composerPasteDraftKey("sent"))];
    assert.deepEqual([h.props.text, h.props.attachments.map(({ file }) => file.paste), ...stored], kept);
  }
});

test("updating navigation metadata for the same saved chat preserves pending edits", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.type("follow-up");
  await h.update({ threadId: "saved", remoteId: "saved" });
  await h.type("newer follow-up");
  await h.update({ nonce: undefined });
  assert.equal(h.props.text, "newer follow-up");
});

test("temporary text and pastes survive sharing rehydration from another window", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.update({ incognito: true });
  await h.type("temporary draft");
  await h.paste("temporary paste");
  await h.update({ share: true });
  assert.equal(h.props.text, "temporary draft");
  assert.equal(h.props.attachments[0]?.file.paste, "temporary paste");
  await h.update({ share: false });
  assert.equal(h.props.text, "temporary draft");
  assert.equal(h.props.attachments[0]?.file.paste, "temporary paste");
});

test("sharing after first save adopts the promoted text-only draft", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.type("follow-up");
  await h.update({ threadId: "saved", remoteId: "saved" });
  await h.update({ share: true });
  assert.equal(h.props.text, "follow-up");
  assert.equal(h.drafts.latestDraft(h.drafts.composerDraftKey("saved")), "");
});

test("switching temporary conversations still clears the old temporary draft", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.update({ incognito: true });
  await h.type("temporary draft");
  await h.update({ runtimeId: "another-temporary-thread" });
  assert.equal(h.props.text, "");
});

test("a saved New chat keeps its follow-up through Compare backgrounding", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.type("first message");
  await h.send();
  await h.update({ threadId: "saved", remoteId: "saved" });
  await h.type("follow-up");
  await h.paste("follow-up paste");
  await h.update({ threadId: null });
  await h.update({ threadId: "saved" });
  assert.equal(h.props.text, "follow-up");
  assert.equal(h.props.attachments[0]?.file.paste, "follow-up paste");
  assert.equal(
    h.drafts.latestDraft(h.drafts.composerDraftKey("saved")),
    "follow-up",
  );
});

test("a bare chat's uninitialized active ID still uses the common New chat slot", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.update({ threadId: "__LOCALID_first", runtimeId: "__LOCALID_first" });
  await h.type("unfinished bare chat");
  await h.paste("bare chat paste");
  h.flush();
  assert.equal(
    h.drafts.readComposerDraft(
      h.drafts.composerDraftKey(h.drafts.NEW_CHAT_DRAFT_ID),
    ),
    "unfinished bare chat",
  );
  assert.deepEqual(
    h.drafts.readPasteDraft(
      h.drafts.composerPasteDraftKey(h.drafts.NEW_CHAT_DRAFT_ID),
    ),
    ["bare chat paste"],
  );
  await h.update({
    threadId: null,
    runtimeId: "__LOCALID_second",
    text: "",
    attachments: [],
  });
  assert.equal(h.props.text, "unfinished bare chat");
  assert.equal(h.props.attachments[0]?.file.paste, "bare chat paste");
});

test("a route changing before its runtime cannot erase the destination's pasted draft", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.update({ threadId: "A", runtimeId: "A", remoteId: "A" });
  await h.type("draft A");
  await h.paste("paste A");
  h.drafts.writeComposerDraft(h.drafts.composerDraftKey("B"), "draft B");
  h.drafts.writePasteDraft(h.drafts.composerPasteDraftKey("B"), ["paste B"]);
  await h.update({ threadId: "B" });
  await h.update({ runtimeId: "B", remoteId: "B", text: "", attachments: [] });
  assert.equal(h.props.text, "draft B");
  assert.equal(h.props.attachments[0]?.file.paste, "paste B");
  assert.deepEqual(
    h.drafts.latestPasteDraft(h.drafts.composerPasteDraftKey("B")),
    ["paste B"],
  );
});

test("a fresh runtime restores pastes from the same common New chat slot", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.type("unfinished");
  await h.paste("unsaved paste");
  await h.update({
    runtimeId: "another-new-runtime",
    text: "",
    attachments: [],
  });
  assert.equal(h.props.text, "unfinished");
  assert.equal(h.props.attachments[0]?.file.paste, "unsaved paste");
});

test("first persistence keeps the guard against a delayed submitted-text write", async (t) => {
  const h = await harness();
  t.after(h.close);
  await h.type("submitted prompt");
  await h.send();
  await h.update({ threadId: "saved", remoteId: "saved" });
  assert.equal(await h.delayedInput("submitted prompt"), false);
  h.flush();
  assert.equal(h.props.text, "");
  assert.equal(h.drafts.latestDraft(h.drafts.composerDraftKey("saved")), "");
  await h.update({ threadId: "other", runtimeId: "other", remoteId: "other" });
  assert.equal(await h.delayedInput("submitted prompt"), true);
  assert.equal(h.props.text, "submitted prompt");
});

test("a query link's chat restores its own slot and leaves the New chat draft alone", async (t) => {
  const h = await harness({ nonce: "query-1" }, (drafts) => {
    drafts.writeComposerDraft(drafts.composerDraftKey(drafts.NEW_CHAT_DRAFT_ID), "unsent work");
    drafts.writeComposerDraft(drafts.composerDraftKey("query-1"), "what is lora");
  });
  t.after(h.close);
  assert.equal(h.props.text, "what is lora");
  await h.type("what is qlora");
  await h.paste("query paste");
  h.flush();
  assert.equal(h.session.get("chat-draft:query-1"), "what is qlora");
  assert.equal(h.drafts.readComposerDraft("chat-draft:__new__"), "unsent work");
  await h.update({ runtimeId: "local-2", nonce: "nonce-2" });
  assert.equal(h.props.text, "unsent work");
  assert.equal(h.props.attachments.length, 0);
  await h.update({ runtimeId: "local-new", nonce: "query-1" });
  assert.equal(h.props.text, "what is qlora");
  assert.equal(h.props.attachments[0]?.file.paste, "query paste");
});

test("a query link's follow-up moves to the saved chat on first persistence", async (t) => {
  const h = await harness({ nonce: "query-1" }, (drafts) => {
    drafts.writeComposerDraft(drafts.composerDraftKey("query-1"), "what is lora");
  });
  t.after(h.close);
  await h.send();
  await h.type("follow-up");
  await h.update({ remoteId: "saved" });
  await h.update({ threadId: "saved" });
  assert.equal(h.props.text, "follow-up");
  h.flush();
  assert.equal(h.drafts.readComposerDraft("chat-draft:saved"), "follow-up");
  assert.equal(h.session.has("chat-draft:query-1"), false);
});

test("a temporary query link shows its text once and never stores it", async (t) => {
  const h = await harness({ nonce: "query-1", incognito: true });
  h.temporary.set("chat-draft:query-1", "private");
  await h.update({ runtimeId: "local-temp" });
  t.after(h.close);
  assert.equal(h.props.text, "private");
  h.flush();
  assert.equal(h.session.size, 0);
  await h.send();
  assert.equal(h.temporary.size, 0);
});

test("a query link opened onto an empty temporary composer still shows its text", async (t) => {
  const h = await harness({ incognito: true });
  t.after(h.close);
  assert.equal(h.props.text, "");
  h.temporary.set("chat-draft:query-2", "reused runtime");
  await h.update({ nonce: "query-2" });
  assert.equal(h.props.text, "reused runtime");
});

test("turning on draft sharing keeps an unsaved query chat's own slot", async (t) => {
  const h = await harness({ nonce: "query-1" }, (drafts) => {
    drafts.writeComposerDraft(drafts.composerDraftKey("query-1"), "what is lora");
  });
  t.after(h.close);
  await h.type("edited query");
  h.flush();
  await h.update({ share: true });
  assert.equal(h.props.text, "edited query");
  assert.equal(h.session.get("chat-draft:query-1"), "edited query");
});

test("with sharing on, a query chat's follow-up survives first persistence", async (t) => {
  const h = await harness({ nonce: "query-1", share: true }, (drafts) => {
    drafts.writeComposerDraft("chat-draft:latest", "unrelated shared draft");
    drafts.writeComposerDraft(drafts.composerDraftKey("query-1"), "what is lora");
  });
  t.after(h.close);
  assert.equal(h.props.text, "what is lora");
  await h.send();
  await h.type("follow-up");
  await h.update({ remoteId: "saved" });
  await h.update({ threadId: "saved" });
  assert.equal(h.props.text, "follow-up");
});

test("with sharing on, sending a query chat leaves the unrelated shared draft alone", async (t) => {
  const h = await harness({ nonce: "query-1", share: true }, (drafts) => {
    drafts.writeComposerDraft("chat-draft:latest", "unsent shared work");
    drafts.writePasteDraft("chat-draft-pastes:latest", ["shared paste"]);
    drafts.writeComposerDraft(drafts.composerDraftKey("query-1"), "what is lora");
  });
  t.after(h.close);
  await h.send();
  await h.update({ remoteId: "saved" });
  await h.update({ threadId: "saved" });
  h.flush();
  assert.equal(h.props.text, "unsent shared work");
  assert.equal(h.drafts.readComposerDraft("chat-draft:latest"), "unsent shared work");
  assert.deepEqual(h.drafts.latestPasteDraft(), ["shared paste"]);
});

test("a side chat's view remounting over its live composer keeps the unsent text", async (t) => {
  const h = await harness({ sideChat: true, text: "half typed" });
  t.after(h.close);
  assert.equal(h.props.text, "half typed");
  h.flush();
  assert.deepEqual([h.session.size, h.temporary.size], [0, 0]);
});

for (const share of [false, true]) {
  test(`a follow-up written with Memory off keeps that when the chat is saved, sharing=${share}`, async (t) => {
    const h = await harness({ nonce: "query-1", share });
    t.after(h.close);
    h.drafts.keepDraftMemoryOff("chat-draft:query-1", true);
    await h.type("follow-up");
    await h.update({ remoteId: "saved" });
    assert.equal(h.drafts.draftMemoryIsOff(h.drafts.composerDraftKey("saved", share)), true);
  });
}
