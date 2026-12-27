// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { beforeEach, test } from "node:test";

import { readSrc } from "./helpers/kit.ts";

register("./store-settings-resolver.mjs", import.meta.url);
const { useChatPreferencesStore } = await import("../src/features/chat/stores/chat-preferences-store.ts");
const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");
const { applyTemporaryChatDefault, applyTemporaryChatDefaultAtLaunch, newChatsStartTemporary } = await import(
  "../src/features/chat/utils/temporary-chat-default.ts"
);

const prefs = useChatPreferencesStore;
const incognito = () => useChatRuntimeStore.getState().incognito;

beforeEach(() => {
  prefs.getState().setTemporaryChatByDefault(false);
  useChatRuntimeStore.getState().setIncognito(false);
});

test("the setting is opt-in: off on a fresh install and for any saved value but true", () => {
  assert.equal(prefs.getInitialState().temporaryChatByDefault, false);
  assert.match(
    readSrc("features/chat/stores/chat-preferences-store.ts"),
    /temporaryChatByDefault: saved\?\.temporaryChatByDefault === true/,
  );
});

test("off, nothing becomes temporary, and an open temporary chat is left alone", () => {
  applyTemporaryChatDefaultAtLaunch("");
  applyTemporaryChatDefault();
  assert.equal(incognito(), false);
  useChatRuntimeStore.getState().setIncognito(true);
  applyTemporaryChatDefault();
  assert.equal(incognito(), true);
});

test("on, launch and new chats are temporary, and an existing chat's link is not", () => {
  prefs.getState().setTemporaryChatByDefault(true);
  assert.equal(newChatsStartTemporary(), true);
  for (const search of ["?thread=a", "?compare=b", "?project=c", "?project=c&thread=a"]) {
    applyTemporaryChatDefaultAtLaunch(search);
    assert.equal(incognito(), false, search);
  }
  for (const search of ["", "?new=n", "?q=hello"]) {
    useChatRuntimeStore.getState().setIncognito(false);
    applyTemporaryChatDefaultAtLaunch(search);
    assert.equal(incognito(), true, search);
  }
});

test("a chat filed in a sidebar section or a project stays saved", () => {
  const between = (src: string, from: string, to: string) => {
    const start = src.indexOf(from);
    assert.ok(start >= 0, from);
    return src.slice(start, src.indexOf(to, start));
  };
  const sidebar = readSrc("components/app-sidebar.tsx");
  assert.match(between(sidebar, "function openNewChatInSection(", "\n  }\n"), /setIncognito\(false\)/);
  assert.match(between(sidebar, "function openNewChat(", "\n  }\n"), /!projectId && newChatsStartTemporary\(\)/);
  const library = readSrc("features/library/chats/chats-library.tsx");
  assert.match(between(library, "const newChatInSection =", "\n  };\n"), /setIncognito\(false\)/);
  assert.match(between(library, "const newChatIn =", "\n  };\n"), /setIncognito\(!id && newChatsStartTemporary\(\)\)/);
  assert.match(readSrc("features/chat/projects-page.tsx"), /function newChatInProject[\s\S]{0,120}setIncognito\(false\)/);
});

test("Start chat on the Copilot connection applies the default before it opens the chat", () => {
  assert.match(
    readSrc("features/chat/chat-providers-dialog.tsx"),
    /async function startCopilotChat\(\) \{[\s\S]*?applyTemporaryChatDefault\(\);\s*await navigate\(\{ to: "\/chat", search: \{ new: newChat \} \}\);/,
  );
});
