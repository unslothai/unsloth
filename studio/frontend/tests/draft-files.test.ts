// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as DraftFilesHook from "../src/features/chat/hooks/use-draft-files.ts";
import * as photos from "../src/features/chat/photo-edit.ts";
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
    "../photo-edit": {},
    "../utils/draft-files": { ...store, draftFiles: async () => [slow, stuck, refused], draftFilesRead: () => false },
    "../utils/composer-draft": { saveDraftFiles: async () => {} },
    "../utils/pasted-text": { draftPasteOf },
  });
  const gate: boolean[] = [];
  const render = () => {
    at = 0;
    useDraftFiles("chat", "scope", String(attachments.length), (restoring) => gate.push(restoring), () => {});
  };
  render();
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

test("a photo a model edited while another chat was open is swapped where it stands", async () => {
  (globalThis as { window?: unknown }).window = globalThis;
  const [photo, edited, other] = [file("photo.jpg"), file("photo.jpg", "edited"), file("other.jpg")];
  await keepDraftFiles("left", [photo, other]);
  await store.replaceDraftFile(photo, edited);
  const attachments = [{ id: "a", file: photo }, { id: "b", file: other }];
  const swapped: [string, unknown][] = [];
  const addAttachment = async (added: File) => {
    const { id, file } = photos.photoEditOf(added)!;
    swapped.push([id, await file]);
  };
  const composer = { getState: () => ({ isEditing: true, attachments }), addAttachment };
  const { useDraftFiles } = loadWithStubs<typeof DraftFilesHook>(new URL("../src/features/chat/hooks/use-draft-files.ts", import.meta.url), {
    "@assistant-ui/react": { useAui: () => ({ composer: () => composer }) },
    react: { useCallback: (fn: unknown) => fn, useEffect: (fn: () => void) => fn(), useRef: (value: unknown) => ({ current: value }) },
    "../photo-edit": photos,
    "../utils/draft-files": store,
    "../utils/composer-draft": { saveDraftFiles: async () => {} },
    "../utils/pasted-text": { draftPasteOf },
  });
  useDraftFiles("left", "scope", "", () => {}, () => {});
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.deepEqual(swapped, [["a", edited]]);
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
  const refs: { current: unknown }[] = [];
  let at = 0;
  const { useDraftFiles } = loadWithStubs<typeof DraftFilesHook>(new URL("../src/features/chat/hooks/use-draft-files.ts", import.meta.url), {
    "@assistant-ui/react": { useAui: () => ({ composer: () => composer }) },
    react: { useCallback: (fn: unknown) => fn, useEffect: (fn: () => void) => fn(), useRef: (value: unknown) => (refs[at++] ??= { current: value }) },
    "../photo-edit": {},
    "../utils/draft-files": store,
    "../utils/composer-draft": { saveDraftFiles },
    "../utils/pasted-text": { draftPasteOf },
  });
  const render = (key: string | null) => {
    at = 0;
    return useDraftFiles(key, "scope", String(attachments.length), () => {}, () => {});
  };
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
      "../photo-edit": {},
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
