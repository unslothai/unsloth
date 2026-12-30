// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";

import { MAX_CHAT_IMAGE_BYTES } from "../src/features/chat/image-normalize.ts";
import {
  type ChatFile,
  groupChatFiles,
} from "../src/features/chat/lib/chat-files.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const components = new URL("../src/features/chat/components/", import.meta.url);
const common = {
  react: React,
  "react/jsx-runtime": jsxRuntime,
  "@hugeicons/react": { HugeiconsIcon: () => null },
  "@hugeicons/core-free-icons": {},
  "@/i18n": { useT: () => (key: string) => key, useLocale: () => "en", translate: (key: string) => key },
  "@/lib/utils": {
    cn: (...values: unknown[]) => values.filter(Boolean).join(" "),
  },
  "@/components/file-viewer": {
    looksLikeText: async (blob: Blob) => !(await blob.text()).includes("\0"),
  },
  "@/components/assistant-ui/math-block-containment": {
    engineFindsSkippedContent: () => true,
  },
  "../attachment-content": {
    decodeHtmlAttachmentBytes: (bytes: Uint8Array) => new TextDecoder().decode(bytes),
  },
};

function file(id: number): ChatFile {
  return {
    id: String(id),
    name: `file-${id}.txt`,
    kind: "file",
    messageId: null,
    prompt: null,
  };
}

test("new inventories only build file groups and rows while the popover content is present", (t) => {
  let files: ChatFile[] = [];
  let present = false;
  const children = (props: { children: React.ReactNode }) => props.children;
  const group = t.mock.fn(groupChatFiles);
  const outputs = t.mock.fn((list: ChatFile[]) => list);
  const { ChatFilesMenu, ActivityPages } = loadWithStubs<{
    ChatFilesMenu: React.FC;
    ActivityPages: React.FC<{ page: string; docked: boolean }>;
  }>(
    new URL("chat-files-menu.tsx", components),
    {
      ...common,
      zustand: {
        create: () => (select: (s: { files: ChatFile[] }) => unknown) =>
          select({ files }),
      },
      "@/components/ui/popover": {
        Popover: children,
        PopoverTrigger: children,
        PopoverContent: (props: { children: React.ReactNode }) =>
          present ? props.children : null,
      },
      "@/components/ui/tooltip": {
        Tooltip: children,
        TooltipContent: children,
      },
      "radix-ui": { Tooltip: { Trigger: children } },
      "../lib/chat-files": {
        arrangeChatFiles: (files: ChatFile[], query: string) =>
          group(files, query, true),
        chatFileBytes: (f: ChatFile) => f.sizeBytes ?? null,
      },
      "../lib/chat-file-preview-source": { chatFilePreviewSource: () => null },
      "@/components/assistant-ui/sandbox-download": {},
      "@/components/assistant-ui/sandbox-files": {},
      "@/components/assistant-ui/sandbox-upload": {},
      "@/components/assistant-ui/message-jump": {},
      "@/components/assistant-ui/chat-snippet-target": {},
      "@/components/assistant-ui/chat-output-target": {},
      "@/components/ui/touch-click": {},
      "../lib/chat-summary": {
        summaryOutputs: outputs,
      },
      "./task-controls": {},
      "./chat-summary": {
        ChatSummaryPage: (props: { outputs: React.ReactNode }) => props.outputs,
        SummaryRow: (props: { data?: string }) =>
          React.createElement("button", { "data-chat-file": props.data }),
        SummaryViewAll: () => null,
        SUMMARY_ICON: "",
        SUMMARY_PREVIEW_ROWS: 5,
        useChatHasMessages: () => true,
      },
      "@/components/segmented-control": { SegmentedControl: () => null },
      "../lib/chat-edits": {},
      "../api/chat-api": {},
      "../stores/chat-edits-store": { useChatEdits: () => [] },
      "../hooks/use-chat-projects": { useChatProjects: () => ({ projects: [] }) },
      "../stores/activity-sidebar-store": {
        useActivitySidebar: (select: (s: { open: boolean }) => unknown) => select({ open: false }),
        useActivitySidebarFits: () => false,
        useActivitySidebarShown: () => false,
      },
      "@/features/library": {
        formatSize: (bytes: number | null) =>
          bytes === null ? null : `${bytes} B`,
        formatCardTime: () => "",
        fileKind: () => "document",
        SortRadio: () => null,
      },
      "@/components/ui/dropdown-menu": {
        DropdownMenu: children,
        DropdownMenuCheckboxItem: children,
        DropdownMenuContent: children,
        DropdownMenuItem: children,
        DropdownMenuLabel: children,
        DropdownMenuSeparator: () => null,
        DropdownMenuTrigger: children,
      },
      "@/components/assistant-ui/composer-model-picker/list-scrollbar": {
        ListScrollbar: () => null,
      },
      "@/hooks/use-scroll-fades": {
        useScrollFades: () => ({
          attach: () => {},
          onScroll: () => {},
          refresh: () => {},
          className: "",
        }),
      },
      "@/components/assistant-ui/use-sandbox-image": {
        useSandboxImage: () => ({
          ref: { current: null },
          state: { status: "idle" },
        }),
      },
      "../image-normalize": { MAX_CHAT_IMAGE_BYTES },
      "../lib/match-ranges": { matchRanges: () => [] },
      "@/components/ui/button": { Button: "button" },
      "react-dom": {},
      "@/lib/build-later": {
        useBuilt: (_: unknown, order: number, { first }: { first: number }) => (order < first ? "built" : "text"),
      },
      "@/lib/chevron-icons": {},
      "@/lib/sort-icon": { SortIcon: [] },
      "@/features/settings": { useShortcut: () => {} },
      "@/lib/native-files": {},
      "@/lib/toast": {},
      "@assistant-ui/react": {},
      "../chat-project-scope": {},
      "../stores/chat-runtime-store": {},
      "../stores/files-project-store": {},
      "../utils/rewind": { userPromptPreview: (text: string) => text },
      "./chat-file-icon": {
        CHAT_FILE_ICON_BUTTON: "",
        ChatFileIcon: () => null,
        chatFileExtension: () => "txt",
      },
      "@/features/browser": { browserPanelAvailable: () => false },
      "@/components/assistant-ui/link-context-menu": {},
      "./chat-header-menu": {},
      "./folder-chooser": {},
      "../stores/side-chat-files": { useSideChatFileSessions: () => [] },
    },
  );
  const render = () => renderToStaticMarkup(React.createElement(ChatFilesMenu));
  for (const size of [1000, 2000]) {
    files = Array.from({ length: size }, (_, i) => file(i));
    assert.match(render(), /aria-label="chatFiles.summary.title"/);
    assert.equal(group.mock.callCount(), 0);
    assert.equal(outputs.mock.callCount(), 0);
  }

  // During the exit animation open is false, but Radix still renders its children.
  files = [file(0), file(1)];
  present = true;
  assert.match(render(), /data-chat-file="1"/);
  assert.ok(outputs.mock.callCount() > 0);

  const skipped = (tag: string) => {
    const html = renderToStaticMarkup(
      React.createElement(ActivityPages, { page: "files", docked: true }),
    );
    const tags = html.match(new RegExp(`<${tag}\\b[^>]*>`, "g")) ?? [];
    return [tags.filter((it) => it.includes("content-visibility:auto")).length, tags.length];
  };
  const prompted = (id: number, promptId: string): ChatFile => ({
    ...file(id),
    prompt: { id: promptId, text: promptId },
  });
  files = Array.from({ length: 60 }, (_, i) => prompted(i, `p${i}`));
  assert.deepEqual(skipped("section"), [60, 60]);
  files = Array.from({ length: 60 }, (_, i) => prompted(i, "p"));
  assert.deepEqual(skipped("li"), [60, 60]);

  // Orders run on across sections, so only the first rows of the list are built with their buttons.
  files = Array.from({ length: 100 }, (_, i) => prompted(i, `p${i >> 1}`));
  const html = renderToStaticMarkup(
    React.createElement(ActivityPages, { page: "files", docked: true }),
  );
  assert.equal(html.match(/data-chat-file=/g)?.length, 100);
  assert.equal(html.match(/chatFiles\.download/g)?.length, 40);
  assert.match(html.replace(/<[^>]*>/g, " "), /file-0 +\.txt/, "a row that is not near keeps its name");
});

test("a clicked file opens in the browser panel, as a page or as a file", async () => {
  const pages: unknown[] = [];
  const views: unknown[] = [];
  const types: (string | undefined)[] = [];
  const origins: unknown[] = [];
  const deleted: unknown[] = [];
  const opened: {
    name: string;
    key?: string;
    type: string;
    text: string;
    diff?: string;
  }[] = [];
  let panel = true;
  const children = (props: { children: React.ReactNode }) => props.children;
  const { openChatFile, dataUrlBlob } = loadWithStubs<{
    openChatFile: (file: ChatFile, options?: { view?: "preview"; load: () => Promise<Blob | null> }) => Promise<boolean>;
    dataUrlBlob: (url: string) => Blob;
  }>(new URL("chat-files-menu.tsx", components), {
    ...common,
    zustand: { create: () => () => null },
    "@/features/browser": {
      useBrowserStore: {
        getState: () => ({
          activeTabId: "tab",
          setFileView: (tab: string, patch: unknown) =>
            views.push([tab, patch]),
        }),
      },
      filesOpenInPanel: () => panel,
      canShowFile: (name: string) => /\.\w+$/.test(name),
      openHtmlInBrowser: (page: unknown) => pages.push(page),
      rereadFileWith: () => undefined,
      openFileInBrowser: (input: {
        blob: Blob;
        name: string;
        key?: string;
        diff?: string;
        contentType?: string;
        sandbox?: unknown;
        deleted?: boolean;
      }) => {
        deleted.push(input.deleted);
        types.push(input.contentType);
        origins.push(input.sandbox);
        void input.blob.text().then((text) =>
          opened.push({
            name: input.name,
            key: input.key,
            type: input.blob.type,
            text,
            ...(input.diff ? { diff: input.diff } : {}),
          }),
        );
      },
    },
    "@/components/assistant-ui/link-context-menu": {
      loadSandboxFile: async () =>
        new Blob(["<p>hi</p>"], { type: "text/html" }),
    },
    "@/components/ui/popover": {
      Popover: children,
      PopoverTrigger: children,
      PopoverContent: children,
    },
    "@/components/ui/tooltip": { Tooltip: children, TooltipContent: children },
    "@/components/ui/button": { Button: "button" },
    "@/components/ui/dropdown-menu": {},
    "@/components/assistant-ui/composer-model-picker/list-scrollbar": {},
    "@/components/assistant-ui/use-sandbox-image": {},
    "@/hooks/use-scroll-fades": {},
    "@/features/library": {},
    "@/features/settings": {},
    "radix-ui": { Tooltip: { Trigger: children } },
    "../lib/chat-files": {},
    "../lib/chat-file-preview-source": {},
    "../lib/match-ranges": {},
    "../image-normalize": {},
    "@/components/assistant-ui/sandbox-download": {},
    "@/components/assistant-ui/sandbox-files": {},
    "@/components/assistant-ui/sandbox-upload": {},
    "@/components/assistant-ui/message-jump": {},
    "@/components/assistant-ui/chat-snippet-target": {},
    "@/components/assistant-ui/chat-output-target": {},
    "@/components/ui/touch-click": {},
    "../lib/chat-summary": {},
    "./chat-summary": {},
    "./task-controls": {},
    "@/components/segmented-control": {},
    "../lib/chat-edits": {},
    "../api/chat-api": {},
    "../stores/chat-edits-store": {},
    "../hooks/use-chat-projects": {},
    "../stores/activity-sidebar-store": {},
    "react-dom": {},
    "@/lib/build-later": {},
    "@/lib/chevron-icons": {},
    "@/lib/native-files": {},
    "@/lib/toast": {},
    "@assistant-ui/react": {},
    "../chat-project-scope": {},
    "../stores/chat-runtime-store": {},
    "../stores/files-project-store": {},
    "../utils/rewind": {},
    "./chat-file-icon": {},
    "./chat-header-menu": {},
    "./folder-chooser": {},
    "../stores/side-chat-files": { useSideChatFileSessions: () => [] },
  });

  const page = file(1);
  page.name = "game.html";
  page.sandbox = { sessionId: "s", name: "game.html" };
  assert.equal(await openChatFile(page), true);
  assert.deepEqual(pages, [
    {
      key: "sandbox:s:game.html",
      sandbox: { sessionId: "s", file: "game.html" },
      name: "game.html",
      code: "<p>hi</p>",
      diff: undefined,
      deleted: false,
      view: "preview",
    },
  ]);

  const snippet = file(2);
  snippet.name = "snippet.py";
  snippet.kind = "code";
  snippet.text = "print(1)";
  assert.equal(await openChatFile(snippet), true);
  const image = file(3);
  image.name = "plot.png";
  image.kind = "image";
  image.dataUrl = "data:image/png;base64,aGk=";
  assert.equal(await openChatFile(image), true);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(opened, [
    {
      name: "snippet.py",
      key: "chat-file:2",
      type: "text/plain",
      text: "print(1)",
    },
    { name: "plot.png", key: "chat-file:3", type: "image/png", text: "hi" },
  ]);

  const edited = file(4);
  edited.name = "notes.md";
  edited.kind = "code";
  edited.text = "b";
  edited.edits = ["@@ -1 +1 @@\n-a\n+b"];
  assert.equal(await openChatFile(edited), true);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(opened.at(-1), {
    name: "notes.md",
    key: "chat-file:4",
    type: "text/plain",
    text: "b",
    diff: "@@ -1 +1 @@\n-a\n+b",
  });
  assert.deepEqual(views, [["tab", { mode: "changes", wrap: true }]]);

  const png = dataUrlBlob("data:image/png,%89PNG%0D%0A%E2%9C%93é");
  assert.equal(png.type, "image/png");
  assert.deepEqual(
    [...new Uint8Array(await png.arrayBuffer())],
    [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0xe2, 0x9c, 0x93, 0xc3, 0xa9],
  );

  for (const [bytes, type] of [["all: build", "text/plain"], ["\0ELF", undefined]] as const) {
    await openChatFile({ ...file(5), name: "Makefile" }, { load: async () => new Blob([bytes], { type: "application/octet-stream" }) });
    assert.equal(types.at(-1), type);
  }

  const picked = { ...file(6), name: "offer.md", sandbox: { sessionId: "project-shop", name: "letters/offer.md" } };
  await openChatFile(picked, { load: async () => new Blob(["Dear"], { type: "text/markdown" }) });
  assert.deepEqual(origins.at(-1), { sessionId: "project-shop", file: "letters/offer.md" }, "Request edits needs its place");

  const gone = { ...picked, edits: ["@@ -1 +0,0 @@\n-Dear"] };
  const missing = async () => {
    throw new Error("HTTP 404", { cause: 404 });
  };
  assert.equal(await openChatFile(gone, { view: "preview", load: missing }), true);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(
    opened.at(-1),
    { name: "offer.md", key: "sandbox:project-shop:letters/offer.md", type: "text/plain", text: "", diff: gone.edits[0] },
    "a missing file still has its diff",
  );
  assert.equal(deleted.at(-1), true);
  assert.deepEqual(views.at(-1), ["tab", { mode: "changes", wrap: true }]);
  await openChatFile(gone, { view: "preview", load: async () => new Blob(["Hi again"]) });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual([opened.at(-1)?.text, deleted.at(-1)], ["Hi again", false], "one made again is shown");
  assert.deepEqual(views.at(-1), ["tab", { mode: "preview" }]);
  await openChatFile({ ...picked, edits: [""] }, { load: missing });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(deleted.at(-1), true);
  assert.deepEqual(opened.at(-1), {
    name: "offer.md", key: "sandbox:project-shop:letters/offer.md", type: "text/plain", text: "",
    diff: "@@ @@\n\\ chatExtras.edits.noLines",
  });
  await assert.rejects(openChatFile(picked, { load: missing }), /404/);
  await assert.rejects(openChatFile(gone, { load: async () => { throw new Error("HTTP 500", { cause: 500 }); } }), /500/);

  panel = false;
  assert.equal(await openChatFile(snippet), false);
});
