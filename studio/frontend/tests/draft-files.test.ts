// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as DraftFilesHook from "../src/features/chat/hooks/use-draft-files.ts";
import * as store from "../src/features/chat/utils/draft-files.ts";
import { saveDraftFiles } from "../src/features/chat/utils/composer-draft.ts";
import { draftPasteOf } from "../src/features/chat/utils/pasted-text.ts";
import { ACCOUNT_DATABASES, DRAFT_FILES_DATABASE } from "../src/lib/account-transition.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { draftFiles, keepDraftFiles, sameFile, unsentFiles } = store;

const file = (name: string, text = "x") => new File([text], name, { lastModified: 1 });

test("a draft's files are kept per chat until sent, and cleared on an account switch", async () => {
  const [zip, text] = [file("a.zip"), file("b.txt")];
  await keepDraftFiles("one", [zip, text]);
  assert.deepEqual([await draftFiles("one"), await draftFiles("two")], [[zip, text], []]);
  assert.deepEqual(unsentFiles("one", [text], [zip]), [text, zip], "one that cannot be attached yet stays");
  await keepDraftFiles("one", []);
  assert.deepEqual(unsentFiles("one", [], [zip]), []);
  assert.ok((ACCOUNT_DATABASES as readonly string[]).includes(DRAFT_FILES_DATABASE));
  assert.deepEqual([sameFile(file("a"), file("a")), sameFile(file("a"), file("a", "xy"))], [true, false]);
});

test("Send waits for a slow restored file until it shows in the composer", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  (globalThis as { window?: unknown }).window = globalThis;
  let reads = 0;
  const [slow, stuck, refused] = [file("slow.txt"), file("stuck.pdf"), file("refused.wav")];
  const attachments: { file: File }[] = [];
  const composer = {
    getState: () => ({ isEditing: true, attachments }),
    addAttachment: (added: File) => (added === refused ? Promise.reject(new Error("no audio")) : new Promise<void>(() => {})),
  };
  const refs: { current: unknown }[] = [];
  let at = 0;
  const { useDraftFiles } = loadWithStubs<typeof DraftFilesHook>(new URL("../src/features/chat/hooks/use-draft-files.ts", import.meta.url), {
    "@assistant-ui/react": { useAui: () => ({ composer: () => composer }) },
    react: { useCallback: (fn: unknown) => fn, useEffect: (fn: () => void) => fn(), useRef: (value: unknown) => (refs[at++] ??= { current: value }) },
    "../utils/draft-files": { ...store, draftFiles: async () => { reads++; return [slow, stuck, refused]; }, draftFilesRead: () => true, hasDraftFiles: () => true },
    "../utils/composer-draft": { saveDraftFiles: async () => {} },
    "../utils/pasted-text": { draftPasteOf },
  });
  const gate: boolean[] = [];
  const render = (paused = false) => {
    at = 0;
    useDraftFiles("chat", "scope", String(attachments.length), (restoring) => gate.push(restoring), () => {}, false, paused);
  };
  render(true);
  await new Promise(setImmediate);
  assert.equal(gate.at(-1), true, "a send waits even before the first read");
  assert.equal(reads, 0, "do not classify a draft with the other pane’s settings");
  render();
  assert.equal(gate.at(-1), true, "a cached file still has to enter the composer");
  await new Promise(setImmediate);
  t.mock.timers.tick(10_000);
  assert.equal(gate.at(-1), true, "both files are still being read");
  attachments.push({ file: slow });
  render();
  assert.equal(gate.at(-1), true);
  attachments.push({ file: stuck });
  render();
  assert.equal(gate.at(-1), false, "a chip on screen has its own state, so its upload does not hold this one");
  attachments.pop();
  render();
  assert.equal(gate.at(-1), false, "removing the chip does not lock Send again");
});

test("reopening a cached composer drops files removed in the other pane, not new additions", async () => {
  (globalThis as { window?: unknown }).window = globalThis;
  const old = file("old.txt"), fresh = file("fresh.txt");
  const attachments = [{ id: "old", file: old }];
  const composer = {
    getState: () => ({ isEditing: true, attachments }),
    attachment: ({ id }: { id: string }) => ({
      remove: async () => { attachments.splice(attachments.findIndex((a) => a.id === id), 1); },
    }),
  };
  const { useDraftFiles } = loadWithStubs<typeof DraftFilesHook>(new URL("../src/features/chat/hooks/use-draft-files.ts", import.meta.url), {
    "@assistant-ui/react": { useAui: () => ({ composer: () => composer }) },
    react: { useCallback: (fn: unknown) => fn, useEffect: (fn: () => void) => fn(), useRef: (current: unknown) => ({ current }) },
    "../utils/draft-files": store,
    "../utils/composer-draft": { saveDraftFiles },
    "../utils/pasted-text": { draftPasteOf },
  });
  const mount = (paused = false) => useDraftFiles("cached", "scope", "old", () => {}, () => {}, false, paused);
  mount();
  await new Promise(setImmediate);
  assert.deepEqual(await draftFiles("cached"), [old]);
  await keepDraftFiles("cached", []);
  mount(true);
  assert.equal(attachments.length, 0, "an inactive pane must not show the removed file");
  mount();
  attachments.push({ id: "new", file: fresh });
  await new Promise(setImmediate);
  assert.deepEqual(await draftFiles("cached"), [fresh]);
});

function draftHook(composer: object) {
  const refs: { current: unknown }[] = [];
  let at = 0;
  const { useDraftFiles } = loadWithStubs<typeof DraftFilesHook>(new URL("../src/features/chat/hooks/use-draft-files.ts", import.meta.url), {
    "@assistant-ui/react": { useAui: () => ({ composer: () => composer }) },
    react: { useCallback: (fn: unknown) => fn, useEffect: (fn: () => void) => fn(), useRef: (value: unknown) => (refs[at++] ??= { current: value }) },
    "../utils/draft-files": store,
    "../utils/composer-draft": { saveDraftFiles },
    "../utils/pasted-text": { draftPasteOf },
  });
  return (...args: Parameters<typeof useDraftFiles>) => {
    at = 0;
    return useDraftFiles(...args);
  };
}

test("focus restores the latest shared files instead of saving an idle composer", async () => {
  (globalThis as { window?: unknown }).window = globalThis;
  const shared = file("B.txt");
  const attachments: { file: File }[] = [];
  const composer = {
    getState: () => ({ isEditing: true, attachments }),
    addAttachment: async (file: File) => { attachments.push({ file }); },
  };
  const renderDraft = draftHook(composer);
  const gate: boolean[] = [];
  const render = async (paused: boolean) => {
    renderDraft("shared", "A", "", (waiting) => gate.push(waiting), () => {}, false, paused, true);
    await new Promise(setImmediate);
  };
  await render(false);
  await render(true);
  assert.equal(gate.at(-1), false, "an idle pane isn't waiting for a file read");
  await keepDraftFiles("shared", [shared]);
  await render(false);
  assert.deepEqual(await draftFiles("shared"), [shared]);
  assert.deepEqual(attachments, [{ file: shared }]);
});

test("an attachment still restoring at handoff cannot replace newer shared files", async () => {
  (globalThis as { window?: unknown }).window = globalThis;
  for (const refocus of [false, true]) {
    const key = "slow-shared-" + refocus;
    const slow = file("slow.zip"), fresh = file("fresh.txt");
    const attachments: { id: string; file: File }[] = [];
    let release!: () => void;
    const blocked = new Promise<void>((done) => { release = done; });
    const hook = draftHook({
      getState: () => ({ isEditing: true, attachments }),
      addAttachment: async (f: File) => {
        if (f === slow) await blocked;
        attachments.push({ id: f.name, file: f });
      },
      attachment: ({ id }: { id: string }) => ({
        remove: async () => { attachments.splice(attachments.findIndex((a) => a.id === id), 1); },
      }),
    });
    const render = (paused: boolean) => hook(key, "A", "", () => {}, () => {}, false, paused, true);
    await keepDraftFiles(key, [slow]);
    render(false);
    await new Promise(setImmediate);
    render(true);
    await keepDraftFiles(key, [fresh]);
    if (refocus) render(false);
    release();
    await new Promise(setImmediate);
    assert.deepEqual((await draftFiles(key)).map((f) => f.name), [fresh.name]);
    render(false);
    await new Promise(setImmediate);
    assert.deepEqual(attachments.map((a) => a.id), [fresh.name]);
  }
});

test("files the composer refuses when two messages are put back stay in the draft", async () => {
  (globalThis as { window?: unknown }).window = globalThis;
  const [photo, dog, lease] = [file("cat.jpg"), file("dog.jpg"), file("lease.pdf")];
  const attachments: { file: File }[] = [];
  const composer = {
    getState: () => ({ isEditing: true, attachments }),
    addAttachment: async (added: File) => {
      if (added !== lease) throw new Error("MCP settings");
      attachments.push({ file: added });
    },
  };
  const renderDraft = draftHook(composer);
  const render = (key: string | null) =>
    renderDraft(key, "scope", String(attachments.length), () => {}, () => {});
  const settled = () => new Promise((resolve) => setTimeout(resolve, 20));
  const putBack = render("new chat");
  await settled();
  render("saved chat");
  putBack([photo, lease]);
  putBack([dog]);
  await settled();
  render("saved chat");
  assert.deepEqual([await draftFiles("saved chat"), await draftFiles("new chat")], [[lease, photo, dog], []]);
  attachments.pop();
  render("saved chat");
  assert.deepEqual(await draftFiles("saved chat"), [photo, dog], "removing the other file's chip removes only that one");
});

for (const key of ["gated chat", null]) {
  test(`Send waits for files put back in ${key ? "a saved" : "a temporary"} chat, and a held one stops if a file is refused`, async () => {
    (globalThis as { window?: unknown }).window = globalThis;
    const [photo, dog] = [file("cat.jpg"), file("dog.jpg")];
    const attachments: { file: File }[] = [];
    let refuse = () => {};
    const composer = {
      getState: () => ({ isEditing: true, attachments }),
      addAttachment: (added: File) =>
        new Promise<void>((_resolve, reject) => {
          if (added === dog) refuse = () => reject(new Error("MCP settings"));
        }),
    };
    const refs: { current: unknown }[] = [];
    let at = 0;
    const { useDraftFiles } = loadWithStubs<typeof DraftFilesHook>(new URL("../src/features/chat/hooks/use-draft-files.ts", import.meta.url), {
      "@assistant-ui/react": { useAui: () => ({ composer: () => composer }) },
      react: { useCallback: (fn: unknown) => fn, useEffect: (fn: () => void) => fn(), useRef: (value: unknown) => (refs[at++] ??= { current: value }) },
      "../utils/draft-files": store,
      "../utils/composer-draft": { saveDraftFiles },
      "../utils/pasted-text": { draftPasteOf },
    });
    const events: (boolean | "stop")[] = [];
    const render = () => {
      at = 0;
      return useDraftFiles(key, "scope", String(attachments.length), (waiting) => events.push(waiting), () => events.push("stop"));
    };
    const settled = () => new Promise((resolve) => setTimeout(resolve, 20));
    const putBack = render();
    await settled();
    assert.equal(events.at(-1), false);
    putBack([photo]);
    putBack([dog]);
    assert.equal(events.at(-1), true, "neither photo shows yet");
    attachments.push({ file: photo });
    render();
    await settled();
    assert.equal(events.at(-1), true, "one of them still does not");
    refuse();
    await settled();
    assert.deepEqual(events.slice(-2), ["stop", false]);
  });
}
