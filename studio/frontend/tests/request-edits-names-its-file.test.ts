// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { chatHost, draftStore, part, run } from "./helpers/chat-host.ts";
import { readSrc } from "./helpers/kit.ts";
import * as projectFiles from "../src/features/chat/utils/project-files.ts";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { tabOnlyEdits } = await import("../src/features/browser/store.ts");
const { sandboxHtmlOrigins } = await import("../src/components/assistant-ui/sandbox-html-images.ts");
const place = { sessionId: "project-shop@1", file: "letters/offer-miller.md" };

test("Request edits says so on the file it attaches, or on the one already there", async () => {
  const placeOf = (file?: File) => structuredClone(projectFiles.projectPlaceOf(file));
  const letter = (at?: typeof place) => projectFiles.withProjectPlace(new File(["9 euros"], "offer-miller.md"), at);
  const { state, added } = await chatHost();
  state.requestEdits("Edit letters/offer-miller.md: ", letter(place));
  state.requestEdits("Edit offer-miller.md: ", letter());
  assert.deepEqual(added.map(placeOf), [{ ...place, edits: "Edit letters/offer-miller.md: " }, undefined]);

  const picked = { ...place, at: 0 };
  const held = letter(picked);
  const second = await chatHost([{}, { file: held }]);
  second.state.requestEdits("Edit letters/offer-miller.md: ", letter(place));
  assert.equal(second.added.length, 0);
  assert.deepEqual(placeOf(held), { ...picked, edits: "Edit letters/offer-miller.md: " });
});

test("a draft keeps what Request edits said about a file it already had", async () => {
  const reload = draftStore();
  const drafts = reload();
  const held = projectFiles.withProjectPlace(new File(["9 euros"], "offer-miller.md"), place);
  await drafts.keepDraftFiles("chat", [held]);
  const { state } = await chatHost([{ file: held }], drafts);
  state.requestEdits("Edit letters/offer-miller.md: ", projectFiles.withProjectPlace(new File(["9 euros"], "offer-miller.md"), place));
  await drafts.keepDraftFiles("chat", [held]);
  const [file] = await reload().draftFiles("chat");
  assert.deepEqual({ ...projectFiles.projectPlaceOf(file) }, { ...place, edits: "Edit letters/offer-miller.md: " });
});

test("the button names the place of a file that goes along", () => {
  const panel = readSrc("features/browser/browser-panel.tsx");
  const blob = new Blob(["9 euros"]);
  const prompt = (attaches: boolean) => {
    const prompts: string[] = [];
    const stage = (text: string) => void prompts.push(text);
    const state = { requestEdits: attaches ? stage : null, sendAnnotations: null };
    const button = run(part(panel, "const fileOf = ", "\nfunction ") + part(panel, "function RequestEditsButton(", "\nfunction "), "RequestEditsButton", {
      ...projectFiles, File, React: { createElement: (_type: unknown, props: object) => props }, tabOnlyEdits, sandboxHtmlOrigins,
      useT: () => (_key: string, values?: { name: string }) => `Edit ${values?.name}: `, useBrowserStore: (select: (from: unknown) => unknown) => select(state),
      tabDownload: () => ({ blob, name: "offer-miller.md" }), libraryFileType: () => "", stageEditsPrompt: stage, cn: () => "",
      IconButton: "", HugeiconsIcon: "", SquareDashedMousePointerIcon: "", ANNOTATE_GLYPH: "", UnsentDot: "",
    }) as (props: unknown) => { onClick: () => void };
    button({ tab: {}, entry: { name: "offer-miller.md" } }).onClick();
    return prompts;
  };
  assert.deepEqual(prompt(true), ["Edit offer-miller.md: "]);
  sandboxHtmlOrigins.set(blob, place);
  assert.deepEqual(prompt(true), ["Edit letters/offer-miller.md: "]);
  assert.deepEqual(prompt(false), ["Edit offer-miller.md: "]);
});

test("a deleted file has no bytes to download, copy or open", () => {
  const panel = readSrc("features/browser/browser-panel.tsx");
  const blob = new Blob([""]);
  const tabDownload = run(part(panel, "function tabDownload(", "\nfunction "), "tabDownload", {
    currentEntry: (tab: { entry: object }) => tab.entry, browserFile: () => blob, pageDownload: () => undefined,
  }) as (tab: { entry: object }) => { blob: Blob } | undefined;
  const entry = { kind: "file", fileId: "f", name: "a.py", contentType: "text/plain" };
  assert.equal(tabDownload({ entry })?.blob, blob);
  assert.equal(tabDownload({ entry: { ...entry, deleted: true } }), undefined);
});
