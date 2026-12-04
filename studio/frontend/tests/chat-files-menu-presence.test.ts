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
  const inspect = t.mock.fn(previewSource.chatFilePreviewSource);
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
      "../lib/chat-files": { groupChatFiles: group },
      "../lib/chat-file-preview-source": { chatFilePreviewSource: inspect },
      "@/components/assistant-ui/sandbox-download": {},
      "@/components/assistant-ui/sandbox-files": {},
      "@/components/assistant-ui/sandbox-upload": {},
      "@/components/assistant-ui/message-jump": {},
      "@/components/ui/touch-click": {},
      "@/features/settings": {},
      "@/lib/native-files": {},
      "@/lib/toast": {},
      "@assistant-ui/react": {},
      "../chat-project-scope": {},
      "../stores/chat-runtime-store": {},
      "../utils/rewind": {},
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

test("a non-image in the preview panel shows its own name and an empty state without fetching a file", () => {
  const { ChatFilePreview } = loadWithStubs<typeof Preview>(
    new URL("chat-file-preview.tsx", components),
    {
      ...common,
      "@/components/ui/button": { Button: "button" },
      "@/components/assistant-ui/use-sandbox-image": {
        useSandboxImage: (url: string | null) => {
          assert.equal(url, null);
          return { ref: null, state: { status: "idle" } };
        },
      },
      "../image-normalize": { MAX_CHAT_IMAGE_BYTES },
      "../lib/chat-file-preview-source": previewSource,
    },
  );
  const text = file(1);
  text.sandbox = { sessionId: "chat", name: text.name };
  const noop = () => {};
  const html = renderToStaticMarkup(
    React.createElement(ChatFilePreview, {
      file: text,
      index: -1,
      count: 1,
      onPrevious: noop,
      onNext: noop,
      onClose: noop,
    }),
  );
  assert.match(html, /aria-label="file-1.txt"/);
  assert.match(html, /library.preview.noPreview/);
  assert.match(html, /aria-label="imageViewer.close"/);
  assert.doesNotMatch(html, /<img\b/);
});
