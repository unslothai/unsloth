// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";

import { borrowedNewerFile, readFileBlob } from "../src/features/browser/file-read-order.ts";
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
  "@/i18n": { useT: () => (key: string) => key, useLocale: () => "en" },
  "@/lib/utils": {
    cn: (...values: unknown[]) => values.filter(Boolean).join(" "),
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
  const { ChatFilesMenu } = loadWithStubs<{ ChatFilesMenu: React.FC }>(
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
        isAttachmentCopy: () => false,
      },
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
      "../hooks/use-chat-projects": {},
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
      "@/lib/sort-icon": { SortIcon: [] },
      "@/features/settings": { useShortcut: () => {} },
      "@/lib/native-files": {},
      "@/lib/toast": {},
      "@assistant-ui/react": {},
      "../chat-project-scope": {},
      "../stores/chat-runtime-store": {},
      "../utils/rewind": {},
      "./chat-file-icon": {
        CHAT_FILE_ICON_BUTTON: "",
        ChatFileIcon: () => null,
        chatFileExtension: () => "txt",
      },
      "@/features/browser": { browserPanelAvailable: () => false },
      "@/components/assistant-ui/link-context-menu": {},
      "@/components/assistant-ui/sandbox-file-load": {},
      "./chat-header-menu": {},
      "./folder-chooser": {},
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
});

test("a clicked file opens in the browser panel, as a page or as a file", async () => {
  const pages: unknown[] = [];
  const views: unknown[] = [];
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
    openChatFile: (
      file: ChatFile,
      options?: { load: () => Promise<Blob>; view: "preview" | "changes"; deleted?: boolean },
    ) => Promise<boolean>;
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
      borrowedNewerFile,
      filesOpenInPanel: () => panel,
      openHtmlInBrowser: (page: unknown) => pages.push(page),
      openFileInBrowser: (input: {
        blob: Blob;
        name: string;
        key?: string;
        diff?: string;
      }) =>
        void input.blob.text().then((text) =>
          opened.push({
            name: input.name,
            key: input.key,
            type: input.blob.type,
            text,
            ...(input.diff ? { diff: input.diff } : {}),
          }),
        ),
    },
    "@/components/assistant-ui/link-context-menu": {},
    "@/components/assistant-ui/sandbox-file-load": {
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
    "@/components/segmented-control": {},
    "../lib/chat-edits": {},
    "../api/chat-api": {},
    "../stores/chat-edits-store": {},
    "../hooks/use-chat-projects": {},
    "@/lib/native-files": {},
    "@/lib/toast": {},
    "@assistant-ui/react": {},
    "../chat-project-scope": {},
    "../stores/chat-runtime-store": {},
    "../utils/rewind": {},
    "./chat-file-icon": {},
    "./chat-header-menu": {},
    "./folder-chooser": {},
  });

  const page = file(1);
  page.name = "game.html";
  page.sandbox = { sessionId: "s", name: "game.html" };
  assert.equal(await openChatFile(page), true);
  assert.equal(pages.length, 1);
  // A sandbox file must carry a working refetch so the tab's Reload re-reads instead of
  // re-showing this snapshot. The closure is fresh per open, so assert the rest by shape and
  // the refetch by behavior.
  const htmlPage = pages[0] as { refetch?: () => Promise<Blob> } & Record<string, unknown>;
  assert.equal(typeof htmlPage.refetch, "function");
  const refetch = htmlPage.refetch as () => Promise<Blob>;
  delete htmlPage.refetch;
  assert.ok(htmlPage.code instanceof Blob);
  assert.equal(await htmlPage.code.text(), "<p>hi</p>");
  assert.deepEqual([...pages], [
    {
      key: "sandbox:s:game.html",
      sandbox: { sessionId: "s", file: "game.html" },
      name: "game.html",
      code: htmlPage.code,
      diff: undefined,
      view: "preview",
    },
  ]);
  assert.equal(await (await refetch()).text(), "<p>hi</p>");

  let projectReads = 0;
  const editedPage = { ...page, edits: ["-before\n+after"] };
  await openChatFile(editedPage, {
    view: "preview",
    load: async () => new Blob([String(++projectReads)]),
  });
  const project = pages[1] as { view: string; code: Blob; refetch: () => Promise<Blob> };
  assert.equal(project.view, "preview");
  assert.equal(await project.code.text(), "1");
  assert.equal(await (await project.refetch()).text(), "2");

  await openChatFile(editedPage, {
    deleted: true,
    view: "changes",
    load: async () => new Blob([String(++projectReads)]),
  });
  const deleted = pages[2] as typeof project;
  assert.equal(deleted.view, "changes");
  assert.equal(deleted.code.size, 0);
  assert.equal(projectReads, 2);
  assert.equal(await (await deleted.refetch()).text(), "3");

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

  // A menu open can finish after a tool refresh and borrow its response.
  // The old diff must not be reattached, even when the file is already open.
  for (const kind of ["markdown", "html", "preview"] as const) {
    const target = kind === "markdown" ? edited : editedPage;
    const path = "sandbox/" + target.name;
    let release!: (blob: Blob) => void;
    const earlier = openChatFile(target, {
      view: kind === "preview" ? "preview" : "changes",
      load: () => readFileBlob(() => new Promise<Blob>((resolve) => { release = resolve; }), path),
    });
    const latest = await readFileBlob(async () => new Blob(["c"]), path);
    release(new Blob(["b"]));
    assert.equal(await earlier, true);
    if (kind === "markdown") {
      await new Promise((resolve) => setTimeout(resolve, 0));
      assert.deepEqual(opened.at(-1), { name: "notes.md", key: "chat-file:4", type: "", text: "c" });
      assert.deepEqual(views.at(-1), ["tab", { mode: "source" }]);
    } else {
      const page = pages.at(-1) as { code: Blob; diff?: string; view: string };
      assert.equal(page.code, latest);
      assert.equal(page.diff, undefined);
      assert.equal(page.view, kind === "preview" ? "preview" : "source");
    }
  }

  const current = { ...editedPage, edits: ["@@ -1 +1 @@\n-b\n+c"] };
  await openChatFile(current, {
    view: "changes",
    load: () => readFileBlob(async () => new Blob(["c"]), "sandbox/game.html"),
  });
  assert.equal((pages.at(-1) as { diff: string }).diff, current.edits[0]);

  const png = dataUrlBlob("data:image/png,%89PNG%0D%0A%E2%9C%93é");
  assert.equal(png.type, "image/png");
  assert.deepEqual(
    [...new Uint8Array(await png.arrayBuffer())],
    [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0xe2, 0x9c, 0x93, 0xc3, 0xa9],
  );

  panel = false;
  assert.equal(await openChatFile(snippet), false);
});
