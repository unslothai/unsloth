// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { type Element, jsxRuntime, open, type Props, react, zustandCreate } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const SETTINGS = new URL("../src/features/settings/", import.meta.url);
const SIGNED_OUT = "unsloth:auth-session-cleared";
const SESSION_MARK = "unsloth_auth_session_mark";

let listeners: Record<string, (event: Props) => void>;
let saved: { text: string; prompt: string; memories: Record<string, Record<string, string>> };
let profile: string;
let writes: unknown[];
let inFlight: Promise<void> | undefined;
let projects: Array<{ id: string; name: string }>;
let sections: Record<"instructions" | "prompt" | "memory", (props: Props) => Element>;

async function reopen(section: (props: Props) => Element) {
  const view = open(section);
  await view.settle();
  return {
    ...view,
    scope: () => view.find("Select")[0].props.value as string,
    pickScope: async (value: string) => {
      view.find("Select")[0].props.onValueChange(value);
      await view.settle();
    },
  };
}

const memoryState = (query: string) => {
  const scope = new URLSearchParams(query).get("project_id") ?? "";
  const entries = Object.entries(saved.memories[scope] ?? {}).map(([key, value]) => [key, { value }]);
  return { scope, body: { profile, enabled: true, thread_enabled: true, revision: 1, used_bytes: 0, max_bytes: 100, entries: Object.fromEntries(entries) } };
};

beforeEach(() => {
  saved = { text: "saved text", prompt: "saved prompt", memories: { "": { a: "memory a", b: "memory b" }, p1: {} } };
  profile = "default";
  writes = [];
  listeners = {};
  inFlight = undefined;
  projects = [{ id: "p1", name: "One" }];
  const globals = globalThis as any;
  globals.window = {
    addEventListener: (type: string, listener: (event: Props) => void) => {
      listeners[type] = listener;
    },
  };
  globals.document = { getElementById: () => null };
  const names = new Proxy({}, { get: (_t, name) => name });
  let drafts: unknown;
  const promptStore = Object.assign(
    (select: any) =>
      select({
        systemPrompt: saved.prompt,
        systemVariables: "",
        setGlobalSystemPrompt: (value: { systemPrompt: string }) => {
          writes.push(value);
          saved.prompt = value.systemPrompt;
        },
      }),
    {},
  );
  const chat: Props = {
    forgetAgentsMd: () => {},
    refreshContextUsage: async () => {},
    useGlobalSystemPromptStore: promptStore,
    SystemPromptEditorDialog: "SystemPromptEditorDialog",
    useChatRuntimeStore: (select: any) => select({ activeThreadId: null, incognito: false, loadedContextLength: 4096 }),
  };
  const known: Props = {
    react,
    zustand: { create: zustandCreate },
    "react/jsx-runtime": jsxRuntime,
    "@/i18n": { useT: () => t },
    "@/lib/utils": { cn: () => "" },
    "@/lib/toast": { toast: { success: () => {} } },
    "@/lib/navigation-nonce": { createNavigationNonce: () => String(Math.random()) },
    "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT, AUTH_SESSION_MARK_KEY: SESSION_MARK },
    "@/features/chat": { ...chat, listChatProjects: async () => projects },
    "@/features/chat/api/chat-api": { listChatProjects: async () => projects },
    "./learned-memory-section": { LearnedMemorySection: "LearnedMemorySection" },
    "../lib/chat-memory-size": { chatMemoryBytes: (s: string) => s.length, normaliseChatMemory: (s: string) => s.trim() },
    "../stores/settings-dialog-store": {
      useSettingsDialogStore: (select: any) => select({ scrollTarget: null, memoryScopeRequested: null }),
    },
    "../api/chat-memory": {
      loadChatMemory: async () => ({ enabled: true, text: saved.text, path: "", maxBytes: 100, lockedByEnvironment: false }),
      updateChatMemory: async (patch: { text?: string }) => {
        writes.push(patch);
        await inFlight;
        saved.text = patch.text ?? saved.text;
        return { enabled: true, text: saved.text, path: "", maxBytes: 100, lockedByEnvironment: false };
      },
    },
    "../api/learned-memory": {
      getMemoryContext: async () => ({ omitted: 0 }),
      requestLearnedMemory: async (query: string, patch?: Props) => {
        const { scope } = memoryState(query);
        if (patch) {
          writes.push(patch);
          await inFlight;
        }
        if (patch?.clear) saved.memories[scope] = {};
        else if (patch?.value === null) delete saved.memories[scope][patch.key];
        else if (patch?.key) saved.memories[scope][patch.key] = patch.value;
        return memoryState(query).body;
      },
    },
  };
  const stubs: Props = new Proxy(known, {
    has: () => true,
    get: (_t, specifier: string) => {
      if (specifier === "../stores/personalization-drafts-store")
        return (drafts ??= loadWithStubs(new URL("stores/personalization-drafts-store.ts", SETTINGS), stubs));
      return known[specifier] ?? names;
    },
  });
  const load = (file: string) => loadWithStubs<Props>(new URL(`components/${file}.tsx`, SETTINGS), stubs);
  sections = {
    instructions: load("chat-memory-section").ChatMemorySection,
    prompt: load("global-system-prompt-section").GlobalSystemPromptSection,
    memory: load("learned-memory-section").LearnedMemorySection,
  };
});

const t = (key: string) => key.split(".").at(-1)!;
const BOXES = [
  ["instructions", "saved text", "save", "cancel"],
  ["prompt", "saved prompt", "save", "cancel"],
  ["memory", "", "Add memory", "Cancel"],
] as const;

for (const [name, original, save, cancel] of BOXES) {
  test(`${name}: typed text survives closing Settings, unsaved, until Save or Cancel`, async () => {
    let view = await reopen(sections[name]);
    assert.equal(view.text(), original);
    assert.equal(view.has(cancel), false);
    await view.type("typed");
    view.close();

    view = await reopen(sections[name]);
    assert.equal(view.text(), "typed");
    assert.equal(view.enabled(save), true);
    assert.equal(view.has(cancel), true);
    assert.deepEqual(writes, [], "closing must not save");

    await view.click(cancel);
    assert.equal(view.text(), original);
    view.close();
    view = await reopen(sections[name]);
    assert.equal(view.text(), original);

    await view.type("typed again");
    await view.click(save);
    assert.equal(writes.length, 1);
    view.close();
    view = await reopen(sections[name]);
    assert.equal(view.text(), name === "memory" ? "" : "typed again");
    assert.equal(view.has(cancel), false);
  });

  for (const [where, type, event] of [
    ["here", SIGNED_OUT, {}],
    ["in another tab", "storage", { key: SESSION_MARK, newValue: null }],
  ] as const) {
    test(`${name}: signing out ${where} drops the unsaved text`, async () => {
      let view = await reopen(sections[name]);
      await view.type("private");
      view.close();
      listeners.storage({ key: "unrelated", newValue: null });
      listeners.storage({ key: SESSION_MARK, newValue: "backfilled" });
      view = await reopen(sections[name]);
      assert.equal(view.text(), "private");
      view.close();
      listeners[type](event);
      view = await reopen(sections[name]);
      assert.equal(view.text(), original);
    });
  }
}

test("a value saved elsewhere does not replace the unsaved text, and shows after Cancel", async () => {
  for (const name of ["instructions", "prompt"] as const) {
    let view = await reopen(sections[name]);
    await view.type("typed");
    view.close();
    saved.text = saved.prompt = "from another window";
    view = await reopen(sections[name]);
    assert.equal(view.text(), "typed");
    await view.click("cancel");
    assert.equal(view.text(), "from another window");
  }
});

test("Cancel in the prompt's own window brings back what the text box held", async () => {
  const view = await reopen(sections.prompt);
  const editor = () => view.find("SystemPromptEditorDialog")[0].props;
  const edit = async (systemPrompt?: string) => {
    editor().onDraftChange({ systemPrompt, systemVariables: undefined });
    await view.settle();
  };
  const close = async (cancel: boolean) => {
    if (cancel) editor().onDiscard();
    editor().onOpenChange(false);
    await view.settle();
  };
  await view.type("typed");
  await edit(undefined);
  assert.equal(view.text(), "saved prompt");
  await close(true);
  assert.equal(view.text(), "typed");

  await edit(undefined);
  await close(false);
  assert.equal(view.text(), "saved prompt");
  assert.equal(view.has("cancel"), false);
  await edit("other");
  await close(true);
  assert.equal(view.text(), "saved prompt");
});

test("each memory scope keeps its own text and Settings reopens on the one being written", async () => {
  let view = await reopen(sections.memory);
  await view.type("personal note");
  await view.pickScope("p1");
  assert.equal(view.text(), "");
  await view.type("project note");
  view.close();

  view = await reopen(sections.memory);
  assert.equal(view.scope(), "p1");
  assert.equal(view.text(), "project note");
  await view.pickScope("personal");
  assert.equal(view.text(), "personal note");
  view.close();

  projects = [];
  view = await reopen(sections.memory);
  assert.equal(view.scope(), "personal");
  assert.equal(view.text(), "personal note");
});

test("unsaved memories stay with the displayed profile", async () => {
  let view = await reopen(sections.memory);
  await view.type("personal note");
  view.close();
  profile = "work";
  view = await reopen(sections.memory);
  assert.equal(view.text(), "");
  await view.type("work note");
  view.close();
  profile = "default";
  view = await reopen(sections.memory);
  assert.equal(view.text(), "personal note");
});

test("editing a saved memory keeps the other unsaved text", async () => {
  let view = await reopen(sections.memory);
  await view.type("new note");
  await view.click("Edit", 0);
  assert.equal(view.text(), "memory a");
  view.close();
  view = await reopen(sections.memory);
  assert.equal(view.text(), "new note", "an untouched edit is not a draft");

  await view.click("Edit", 0);
  await view.type("memory a changed");
  await view.click("Edit", 1);
  assert.equal(view.text(), "memory b");
  await view.click("Edit", 0);
  assert.equal(view.text(), "memory a changed");
  view.close();

  view = await reopen(sections.memory);
  assert.equal(view.text(), "memory a changed");
  await view.click("Save changes");
  assert.equal(saved.memories[""].a, "memory a changed");
  assert.equal(view.text(), "new note");

  await view.click("Edit", 0);
  await view.type("gone");
  await view.click("Delete", 0);
  assert.equal(view.text(), "new note");
});

function holdSave() {
  let finish!: () => void;
  inFlight = new Promise((done) => (finish = done));
  return finish;
}

test("instructions: typing back to the old text during a save is kept", async () => {
  const view = await reopen(sections.instructions);
  await view.type("typed");
  const finish = holdSave();
  await view.click("save");
  await view.type("saved text");
  finish();
  await view.settle();
  assert.equal(saved.text, "typed");
  assert.equal(view.text(), "saved text");
  assert.equal(view.enabled("save"), true);
});

for (const [label, startEdit] of [["Delete memories", false], ["Delete", true]] as const) {
  test(`memory: "${label}" finishing after Settings reopens keeps text typed since`, async () => {
    let view = await reopen(sections.memory);
    if (startEdit) await view.click("Edit", 0);
    await view.type("old draft");
    const finish = holdSave();
    await view.click(label);
    view.close();

    view = await reopen(sections.memory);
    assert.equal(view.text(), "old draft");
    await view.type("typed since");
    finish();
    await view.settle();
    assert.equal(saved.memories[""].a, undefined);
    assert.equal(view.text(), "typed since");
  });

  test(`memory: "${label}" still drops the draft it covered`, async () => {
    const view = await reopen(sections.memory);
    if (startEdit) await view.click("Edit", 0);
    await view.type("old draft");
    await view.click(label);
    assert.equal(view.text(), "");
  });
}
