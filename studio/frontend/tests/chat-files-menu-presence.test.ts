// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";

import type * as Preview from "../src/features/chat/components/chat-file-preview.tsx";
import { MAX_CHAT_IMAGE_BYTES } from "../src/features/chat/image-normalize.ts";
import * as previewSource from "../src/features/chat/lib/chat-file-preview-source.ts";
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
  const inspect = t.mock.fn(previewSource.chatFilePreviewKind);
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
      "../lib/chat-file-preview-source": {
        chatFilePreviewKind: inspect,
        chatFilePreviewSource: () => null,
      },
      "@/components/assistant-ui/sandbox-download": {},
      "@/components/assistant-ui/sandbox-files": {},
      "@/components/assistant-ui/sandbox-upload": {},
      "@/components/assistant-ui/message-jump": {},
      "@/components/assistant-ui/chat-snippet-target": {},
      "@/components/assistant-ui/chat-output-target": {},
      "@/components/ui/touch-click": {},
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
      "./chat-file-preview": {},
      "./chat-header-menu": {},
    },
  );
  const render = () => renderToStaticMarkup(React.createElement(ChatFilesMenu));
  for (const size of [1000, 2000]) {
    files = Array.from({ length: size }, (_, i) => file(i));
    assert.match(render(), /aria-label="chatFiles.title"/);
    assert.equal(group.mock.callCount(), 0);
    assert.equal(inspect.mock.callCount(), 0);
  }

  // During the exit animation open is false, but Radix still renders its children.
  files = [file(0), file(1)];
  present = true;
  assert.match(render(), /data-chat-file="1"/);
  assert.ok(group.mock.callCount() > 0);
  assert.ok(inspect.mock.callCount() > 0);
});

function loadPreview(stubs: Record<string, unknown> = {}) {
  return loadWithStubs<typeof Preview>(
    new URL("chat-file-preview.tsx", components),
    {
      ...common,
      "@/components/ui/button": { Button: "button" },
      "@/components/assistant-ui/use-sandbox-image": {
        useSandboxImage: () =>
          assert.fail("unexpected image loader for a non-image"),
      },
      "@/components/assistant-ui/link-context-menu": {
        loadSandboxFile: () => new Promise(() => {}),
      },
      "@/components/code-source-view": {
        CodeSourceView: (props: { code: string; language: string }) =>
          React.createElement(
            "pre",
            { "data-language": props.language },
            props.code,
          ),
      },
      "../artifacts/html-frame": {
        ArtifactHtmlFrame: () => React.createElement("iframe"),
      },
      "../attachment-content": {
        attachmentTextLanguage: (name: string) =>
          name.endsWith(".py") ? "python" : null,
      },
      "../image-normalize": { MAX_CHAT_IMAGE_BYTES },
      "../lib/chat-file-preview-source": previewSource,
      "./chat-file-icon": {
        CHAT_FILE_ICON_BUTTON: "",
        ChatFileIcon: () => null,
      },
      "@/components/ui/tooltip": {
        Tooltip: (props: { children: React.ReactNode }) => props.children,
        TooltipTrigger: (props: { children: React.ReactNode }) =>
          props.children,
        TooltipContent: () => null,
      },
      ...stubs,
    },
  );
}

function renderPreview(target: ChatFile) {
  const { ChatFilePreview } = loadPreview();
  const noop = () => {};
  return renderToStaticMarkup(
    React.createElement(ChatFilePreview, {
      file: target,
      kind: previewSource.chatFilePreviewKind(target),
      index: 0,
      count: 1,
      onPrevious: noop,
      onNext: noop,
      onClose: noop,
    }),
  );
}

test("a file that can only be saved renders no preview and skips the image loader", () => {
  const archive = file(1);
  archive.name = "archive.zip";
  archive.sandbox = { sessionId: "chat", name: archive.name };
  assert.equal(renderPreview(archive), "");
});

test("an inline snippet previews its text with the language from its name", () => {
  const snippet = file(2);
  snippet.name = "snippet.py";
  snippet.kind = "code";
  snippet.text = "print('hi')";
  const html = renderPreview(snippet);
  assert.match(html, /data-language="python"/);
  assert.match(html, /print\(&#x27;hi&#x27;\)/);
});

test("a sandbox text file shows a loading state until it is read", () => {
  const notes = file(3);
  notes.sandbox = { sessionId: "chat", name: notes.name };
  assert.match(renderPreview(notes), /common\.loading/);
});

test("an HTML file opens as a rendered page with a code toggle", () => {
  const page = file(4);
  page.name = "page.html";
  page.kind = "html";
  page.text = "<p>hi</p>";
  const html = renderPreview(page);
  assert.match(html, /<iframe/);
  assert.match(html, /aria-selected="true"/);
  assert.match(html, /library\.preview\.code/);
});

test("an edited file opens on its changes, as a diff", () => {
  const notes = file(5);
  notes.name = "notes.md";
  notes.kind = "file";
  notes.sandbox = { sessionId: "chat", name: notes.name };
  notes.edits = ["@@ -1 +1 @@\n-a\n+b"];
  const html = renderPreview(notes);
  assert.match(html, /data-language="diff"/);
  assert.match(html, /chatFiles\.changes/);
});
