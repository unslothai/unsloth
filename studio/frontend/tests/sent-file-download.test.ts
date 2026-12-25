// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { jsxRuntime, open, type Props, react } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const accept = await import("../src/features/chat/open-document-accept.ts");
const content = await import("../src/features/chat/attachment-content.ts");
const viewer = await import("../src/components/file-viewer/kind.ts");
const { selectAttachmentSource } = await import("../src/components/assistant-ui/attachment-selection.ts");

const SRC = new URL("../src/", import.meta.url);
const ORIGINAL = "\u0000original bytes";
const names: Props = new Proxy({}, { get: (_target, name) => name });

let served: Blob | null;
let saved: [string, string][];
let opened: Props[];
let attachment: Props;

const stubs: Props = {
  react: { ...react, useContext: () => null, createContext: () => ({}), isValidElement: () => true, lazy: () => "Lazy", Suspense: "Suspense" },
  "react/jsx-runtime": jsxRuntime,
  "@assistant-ui/react": { useAuiState: (select: any) => select({ message: { id: "m" }, attachment: { ...attachment, id: "a" } }), useAui: () => ({}) },
  "zustand/shallow": { useShallow: (select: unknown) => select },
  "radix-ui": { Slot: { Root: "Slot" } },
  "@tanstack/react-router": { useNavigate: () => () => {} },
  "@/i18n": { useT: () => (key: string) => key, translate: (key: string) => key, getLocale: () => "en" },
  "@/components/file-viewer": viewer,
  "@/components/file-viewer/kind": viewer,
  "@/components/assistant-ui/attachment-selection": { selectAttachmentSource },
  "@/features/library": { ...names, useLibraryFavorite: () => false, startLibraryChat: () => {} },
  "@/features/chat": {
    ...accept,
    parseAttachmentText: content.parseAttachmentText,
    attachmentBodyText: content.attachmentBodyText,
    attachmentTextLanguage: () => null,
    truncateAttachmentPreviewText: (text: string) => ({ text, truncated: false }),
    countAttachmentTextLines: () => 1,
    isPastedTextFile: () => false,
    isPastedTextContent: () => false,
    fetchChatAttachmentBlob: async (_message: string, _attachment: string, allowMissing = false) => {
      if (!served && !allowMissing) throw new Error("Attachment not found");
      return served;
    },
  },
  "@/features/browser": {
    openFileInBrowser: (file: Props) => opened.push(file),
    canShowFile: (name: string, type: string) => !type || type.startsWith("text/") || name.endsWith(".html"),
    filesOpenInBrowser: () => false,
    browserPanelAvailable: () => true,
    browserTabType: () => null,
    textFileKind: () => null,
  },
  "@/lib/toast": { toast: { error: assert.fail } },
  "@/lib/api-base": { isTauri: false, isStudioUrl: () => false },
  "@/lib/native-files": {
    downloadFile: async (blob: Blob, name: string) => void saved.push([name, await blob.text()]),
    isDownloadCancelled: () => false,
  },
};
const loaded = new Map<string, Props>();
const modules: Props = new Proxy(stubs, {
  has: () => true,
  get: (_target, specifier: string) => {
    if (stubs[specifier]) return stubs[specifier];
    const file = /^(?:\.|@\/components\/assistant-ui)\/((?:attachment-|link-|use-attachment-|sent-)[\w-]+)$/.exec(specifier)?.[1];
    if (!file) return names;
    const extension = /^(use|sent)-/.test(file) ? "ts" : "tsx";
    if (file === "attachment-browser-open-context") return { AttachmentBrowserOpenContext: { Provider: "Opener" } };
    if (file === "attachment-viewer-meta") return { attachmentViewerMeta: () => "" };
    if (!loaded.has(file)) loaded.set(file, loadWithStubs(new URL(`components/assistant-ui/${file}.${extension}`, SRC), modules));
    return loaded.get(file);
  },
});
const { AttachmentPreviewDialog } = modules["./attachment-preview"];
const { FileMenuContent } = modules["./link-menu-content"];

const wrapped = (name: string, text: string) => `<attachment name=${name}>\n${text}\n</attachment>`;
const SENT: [name: string, type: string, text: string, body: string, shown: boolean][] = [
  ["budget.xls", "application/vnd.ms-excel", wrapped("budget.xls", "Sheet: A\n1 | 2"), "Sheet: A\n1 | 2", true],
  ["letter.doc", "application/msword", wrapped("letter.doc", "Dear"), "Dear", true],
  ["memo.dot", "application/msword", wrapped("memo.dot", "Dear, see the graph below"), "Dear, see the graph below", true],
  ["talk.pot", "application/vnd.ms-powerpoint", wrapped("talk.pot", "Slide 1"), "Slide 1", true],
  ["mail.eml", "message/rfc822", wrapped("mail.eml", "From: a"), "From: a", true],
  ["quick.msg", "", wrapped("quick.msg", "From: a"), "From: a", true],
  ["photos.zip", "application/zip", "[photos.zip: only the python tool can read this file]", "[photos.zip: only the python tool can read this file]", false],
  // Chats saved before the server read these files keep the labelled form.
  ["note.odt", "application/vnd.oasis.opendocument.text", "[ODT: note.odt]\nHello", "Hello", true],
  ["memo.odt", "application/vnd.oasis.opendocument.text", wrapped("memo.odt", "Hello"), "Hello", true],
  ["Sales.ODS", "application/vnd.oasis.opendocument.spreadsheet", wrapped("Sales.ODS", "Sheet: A"), "Sheet: A", true],
  ["brief.rtf", "application/rtf", wrapped("brief.rtf", "Hello"), "Hello", true],
  ["scan.odt", "application/vnd.oasis.opendocument.text", "[scan.odt: only the python tool can read this file]", "[scan.odt: only the python tool can read this file]", false],
  ["page.html", "text/html", "[HTML: page.html]\nHello", "Hello", true],
];
const OWN_TEXT: [string, string, string][] = [
  ["notes.txt", "text/plain", "a\nb"],
  ["tool.py", "text/x-python", "print(1)"],
  ["rows.csv", "text/csv", "a,b"],
  ["readme.md", "text/markdown", "# a"],
  ["deps.dot", "application/msword", "digraph deps {\n  a -> b\n}"],
  ["messages.pot", "application/vnd.ms-powerpoint", 'msgid "Save"\nmsgstr ""'],
];
const settle = () => new Promise((done) => setTimeout(done, 5));

async function sent(name: string, contentType: string, text: string, original: boolean) {
  attachment = { type: "document", name, contentType, content: [{ type: "text", text }], ...(original && { original: { sha256: "a", sizeBytes: 1 } }) };
  const view = open(AttachmentPreviewDialog, () => ({ children: { type: "chip", props: {} } }));
  await view.settle();
  return view;
}

async function savedFrom(way: "menu" | "window", view: Awaited<ReturnType<typeof sent>>) {
  saved = [];
  if (way === "window") {
    view.find("Slot")[0].props.onClick();
    await view.settle();
    await settle();
    await view.settle();
    view.find("MediaViewer")[0].props.actions.onDownload();
  } else {
    const file = view.find("Slot").find(({ props }) => props.onContextMenu);
    file?.props.onContextMenu({ preventDefault() {}, clientX: 0, clientY: 0 });
    await view.settle();
    const menu = open(FileMenuContent, () => ({ file: view.find("Suspense")[0].props.children.props.file }));
    await menu.settle();
    menu.find("ContextMenuItem").find(({ props }) => JSON.stringify(props.children).includes("linkMenu.saveAs"))!.props.onSelect();
  }
  await settle();
  return saved;
}

beforeEach(() => {
  served = new Blob([ORIGINAL], { type: "application/octet-stream" });
  saved = [];
  opened = [];
  Object.assign(globalThis, { requestAnimationFrame: () => 0, cancelAnimationFrame: () => {} });
});

for (const [name, type, text, body, shown] of SENT) {
  const textName = name.replace(/\.\w+$/, ".txt");
  test(`a sent ${name} is saved as the file it was, or as .txt when that is gone`, async () => {
    for (const way of ["menu", "window"] as const) {
      assert.deepEqual(await savedFrom(way, await sent(name, type, text, true)), [[name, ORIGINAL]], way);
      assert.deepEqual(await savedFrom(way, await sent(name, type, text, false)), [[textName, body]], way);
      for (const left of [new Blob([body], { type: "text/plain; charset=utf-8" }), null]) {
        served = left;
        assert.deepEqual(await savedFrom(way, await sent(name, type, text, true)), [[textName, body]], way);
      }
      served = new Blob([ORIGINAL], { type: "application/octet-stream" });
    }
  });
  test(`the panel saves a sent ${name} the same way, and shows what it showed`, async () => {
    const show = async (original: boolean): Promise<Props> => {
      opened = [];
      (await sent(name, type, text, original)).find("Opener")[0].props.value();
      await settle();
      const { blob, original: load, ...rest } = opened[0];
      return { ...rest, text: await blob.text(), file: load && (await load()) };
    };
    const { name: tab, text: seen, file } = await show(true);
    assert.deepEqual([tab, seen], shown ? [textName, body] : [name, ORIGINAL]);
    if (shown) assert.deepEqual([file.name, await file.text()], [name, ORIGINAL]);
    const gone = await show(false);
    assert.deepEqual([gone.name, gone.text, gone.plainText], [textName, body, true]);
  });
}

for (const [name, type, body] of OWN_TEXT) {
  test(`a sent ${name} keeps its name with or without its original`, async () => {
    for (const way of ["menu", "window"] as const) {
      if (way === "window" && type !== "text/plain" && type !== "text/x-python") continue;
      assert.deepEqual(await savedFrom(way, await sent(name, type, wrapped(name, body), true)), [[name, ORIGINAL]], way);
      assert.deepEqual(await savedFrom(way, await sent(name, type, wrapped(name, body), false)), [[name, body]], way);
    }
  });
}

for (const [name, type, body] of [...OWN_TEXT, ["work.ipynb", "application/x-ipynb+json", '{"cells": []}']]) {
  test(`the panel keeps a sent ${name} as it was when its original is gone or was never kept`, async () => {
    served = new Blob([body], { type: "text/plain; charset=utf-8" });
    for (const original of [true, false]) {
      opened = [];
      (await sent(name, type, wrapped(name, body), original)).find("Opener")[0].props.value();
      await settle();
      const { blob, name: tab, contentType, plainText } = opened[0];
      assert.deepEqual([tab, contentType, plainText, await blob.text()], [name, type, false, body]);
    }
  });
}

test("a panel tab whose file was deleted still has its text to save, and a file with no text is an error", async () => {
  (await sent("notes.txt", "text/plain", wrapped("notes.txt", "a"), true)).find("Opener")[0].props.value();
  await settle();
  served = null;
  assert.equal(await opened[0].original(), null);
  const { storedOriginal } = modules["./sent-attachment-file"];
  await assert.rejects(storedOriginal({ name: "scan.pdf", kind: "document", hasOriginal: true }, "m", "a"));
});

test("Download in the panel saves the file whose text it shows", async () => {
  let incognito = false;
  const recorded: boolean[] = [];
  const known: Props = {
    ...stubs,
    "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => ({ incognito }) } },
    "./address": { safeDownloadName: (name: string) => name },
    "./download-activity": { beginDownload: () => {}, finishDownload: () => true },
    "./download-approval-queue": { approveDownload: async () => true },
    "./download-safety": { withTypeExtension: (name: string) => name, isDangerousDownload: () => false },
    "./history-store": { useBrowserHistoryStore: { getState: () => ({ recordDownload: (_item: unknown, temporary: boolean) => (recorded.push(temporary), "h") }) } },
    "./prefs-store": { useBrowserPrefsStore: { getState: () => ({ askWhereToSave: false }) } },
  };
  const downloads: Props = loadWithStubs(
    new URL("features/browser/downloads.ts", SRC),
    new Proxy(known, { has: () => true, get: (_target, specifier: string) => known[specifier] ?? names }),
  );
  const blob = new Blob(["Hello"], { type: "text/plain" });
  const download = { blob, name: "note.txt", contentType: "text/plain", url: null };
  await downloads.saveShownFile(download);
  downloads.shownOriginals.set(blob, async () => new File([ORIGINAL], "note.odt"));
  await downloads.saveShownFile(download);
  downloads.shownOriginals.set(blob, async () => null);
  await downloads.saveShownFile(download);
  assert.deepEqual(saved, [["note.txt", "Hello"], ["note.odt", ORIGINAL], ["note.txt", "Hello"]]);
  recorded.length = 0;
  for (const startedIn of [false, true]) {
    for (const file of [new File([ORIGINAL], "note.odt"), null]) {
      incognito = startedIn;
      downloads.shownOriginals.set(blob, async () => {
        incognito = !startedIn;
        return file;
      });
      await downloads.saveShownFile(download);
    }
  }
  assert.deepEqual(recorded, [false, false, true, true], "the chat it was started in decides");
});
