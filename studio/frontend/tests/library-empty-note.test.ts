// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */
import assert from "node:assert/strict";
import { test } from "node:test";

import { jsxRuntime, open, type Props, react } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const viewer = await import("../src/components/file-viewer/kind.ts");
const fileName = await import("../src/features/library/file-name.ts");
const noteText = await import("../src/features/library/note-text.ts");
const fileKind = await import("../src/features/library/file-kind.ts");

const names: Props = new Proxy({}, { get: (_target, name) => name });
const nothing = () => undefined;

function library(file: { id?: string; name?: string; text: string; truncated?: boolean }) {
  const id = file.id ?? "upload:1";
  const name = file.name ?? "Untitled note.md";
  const disk = { text: file.text, updatedAt: 1 };
  const player = { stops: 0 };
  const item = () => ({
    id, name, fileName: name, contentType: name.endsWith(".md") ? "text/markdown" : "text/plain", source: "uploaded", favorite: false,
    fileUrl: "/file", updatedAt: disk.updatedAt, sizeBytes: disk.text.length,
  });
  const known: Props = {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@tanstack/react-router": { useBlocker: nothing },
    "@/i18n": { useT: () => (key: string) => key, useLocale: () => "en" },
    "@/lib/time-format": { useTimeFormat: nothing },
    "@/lib/utils": { cn: () => "" },
    "@/lib/toast": { toast: { error: assert.fail } },
    "@/components/file-viewer": { ...viewer, DocumentView: "DocumentView" },
    "../api": {
      errorMessage: String,
      fetchLibraryText: async (from: Props) => ({
        ...noteText.decodeNote(new TextEncoder().encode(from.id === id ? disk.text : ""), false), truncated: file.truncated ?? false,
      }),
      writeLibraryText: async (_id: string, bytes: Uint8Array | string) => {
        disk.text = typeof bytes === "string" ? bytes : new TextDecoder().decode(bytes);
        disk.updatedAt += 1;
      },
    },
    "../audio-items": { audioDetail: () => null, audioWorkflow: () => null },
    "../audio-playback": { stopLibraryAudio: () => void player.stops++ },
    "../file-kind": fileKind,
    "../file-name": fileName,
    "../format": { formatCardTime: () => "", formatSize: () => "" },
    "../hooks": {
      useLibraryAudioPeaks: () => null,
      useLibraryDocument: () => ({ file: new Blob([disk.text]), error: null }),
      useLibraryPreviewUrl: () => ({ url: null, error: null, retry: () => false }),
    },
    "../note-text": noteText,
    "../origin": { useLibraryOrigin: () => () => null },
    "../reveal": { canReveal: () => false, useRevealLabel: () => null },
  };
  const { LibraryPreview } = loadWithStubs<any>(
    new URL("../src/features/library/components/library-preview.tsx", import.meta.url),
    new Proxy(known, { has: () => true, get: (_target, path: string) => known[path] ?? names }),
  );
  const shown = { item: null as Props | null };
  const page = open(LibraryPreview, () => ({
    item: shown.item && { ...item(), id: shown.item.id },
    onOpenChange: (stays: boolean) => !stays && (shown.item = null),
    onSaved: nothing,
  }));
  const editor = () => page.find("textarea")[0]?.props;
  return {
    disk,
    player,
    editor,
    preview: () => page.find("MarkdownPreview")[0]?.props.markdown,
    viewer: () => page.find("MediaViewer")[0].props,
    openOther: async () => ((shown.item = { ...item(), id: "upload:2" }), await page.settle()),
    show: async () => ((shown.item = item()), await page.settle()),
    close: async () => (page.find("MediaViewer")[0].props.onOpenChange(false), await page.settle(), await page.settle()),
    type: async (value: string) => (editor().onChange({ target: { value } }), await page.settle()),
    save: async () => {
      page.find("MediaViewer")[0].props.onKeyDown({ ctrlKey: true, code: "KeyS", key: "s", preventDefault: nothing });
      await page.settle();
      await page.settle();
    },
    press: async (label: string) => {
      page.find("button", { "aria-label": `library.preview.${label}` })[0].props.onClick();
      await page.settle();
    },
  };
}

test("a new note opens in the editor with the cursor in it, and stays there after a save", async () => {
  const note = library({ text: "" });
  await note.show();
  assert.equal(note.editor()?.value, "", "a new note opened on a page nobody can write on");
  assert.equal(note.editor().autoFocus, true);
  await note.type("Buy milk");
  await note.save();
  assert.equal(note.disk.text, "Buy milk");
  assert.equal(note.editor()?.value, "Buy milk", "saving threw the writer out of the editor");
  await note.type("Buy milk and call Anna");
  await note.close();
  assert.equal(note.disk.text, "Buy milk and call Anna");
  await note.show();
  assert.equal(note.editor(), undefined);
  assert.equal(note.preview(), "Buy milk and call Anna");
});

test("a note with nothing but spaces, or emptied and opened again, opens in the editor", async () => {
  const blank = library({ text: " \n\t\n" });
  await blank.show();
  assert.equal(blank.editor()?.value, " \n\t\n");

  const emptied = library({ text: "Old list" });
  await emptied.show();
  assert.equal(emptied.preview(), "Old list");
  await emptied.press("code");
  assert.equal(emptied.editor().autoFocus, false);
  await emptied.type("");
  await emptied.press("preview");
  await emptied.save();
  assert.equal(emptied.editor(), undefined, "the view changed under an open note");
  await emptied.close();
  await emptied.show();
  assert.equal(emptied.editor()?.value, "");
});

test("a note being written is still in the editor after a look at another empty one", async () => {
  const note = library({ text: "" });
  await note.show();
  await note.type("Buy milk");
  await note.save();
  await note.openOther();
  assert.equal(note.editor()?.value, "");
  await note.show();
  assert.equal(note.editor()?.value, "Buy milk");
});

test("Preview and Code keep working on an empty note", async () => {
  const note = library({ text: "" });
  await note.show();
  await note.press("preview");
  assert.equal(note.editor(), undefined);
  assert.equal(note.preview(), "");
  await note.press("code");
  assert.ok(!note.editor().autoFocus, "the button that was pressed keeps the focus");
});

test("an empty file that is no note, or too large to edit, opens as before", async () => {
  const plain = library({ name: "list.txt", text: "" });
  await plain.show();
  assert.ok(!plain.editor().autoFocus);

  const large = library({ text: "\n\n", truncated: true });
  await large.show();
  assert.equal(large.editor(), undefined);
  assert.match(large.preview(), /…$/);
});

test("empty files that cannot be written in stay a preview", async () => {
  for (const id of ["attachment:m:a", "sandbox:t:note.md"]) {
    const file = library({ id, text: "" });
    await file.show();
    assert.equal(file.editor(), undefined, id);
    assert.equal(file.preview(), "", id);
  }
});

test("while its text loads a note keeps the focus off the toolbar, where a space would open the zoom menu", async () => {
  Object.assign(globalThis, { document: { activeElement: null }, HTMLElement: class {} });
  const { MediaViewer } = loadWithStubs<any>(
    new URL("../src/components/media-viewer.tsx", import.meta.url),
    new Proxy({
      react: { ...react, lazy: () => names },
      "react/jsx-runtime": jsxRuntime,
      "@/i18n": { useT: () => (key: string) => key, useLocale: () => "en" },
      "@/lib/utils": { cn: () => "" },
      "@/features/images/edit-bar/edit-session": { useEditSession: (pick: any) => pick({ mode: null, shrink: 1 }) },
      "./project-submenu": { useProjectSubmenu: () => ({ submenu: null, dialog: null }) },
    } as Props, { has: () => true, get: (known, path: string) => known[path] ?? names }),
  );
  const focusOnOpen = async (options: Parameters<typeof library>[0]) => {
    const file = library(options);
    await file.show();
    const window = open(MediaViewer, () => ({ ...file.viewer(), children: null }));
    await window.settle();
    let focused = "the first control";
    window.find("DialogContent")[0].props.onOpenAutoFocus({
      preventDefault: () => (focused = "nothing"),
      currentTarget: { focus: () => (focused = "the window") },
    });
    return focused;
  };
  assert.equal(await focusOnOpen({ text: "" }), "the window");
  for (const other of [
    { text: "Buy milk" },
    { name: "list.txt", text: "" },
    { name: "table.csv", text: "" },
    { id: "attachment:m:a", text: "" },
  ]) assert.equal(await focusOnOpen(other), "the first control");
});

test("opening a file leaves the clip that is playing alone", async () => {
  const file = library({ text: "Buy milk" });
  await file.show();
  await file.close();
  assert.equal(file.player.stops, 0);
});
