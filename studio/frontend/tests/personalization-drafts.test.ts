// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { type Element, jsxRuntime, open, type Props, react, zustandCreate } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as repeatedClick from "../src/lib/repeated-click.ts";

const SETTINGS = new URL("../src/features/settings/", import.meta.url);
const SIGNED_OUT = "unsloth:auth-session-cleared";
const SESSION_MARK = "unsloth_auth_session_mark";

let listeners: Record<string, (event: Props) => void>;
let saved: { text: string; prompt: string; memories: Record<string, Record<string, string>> };
let writes: unknown[];
let inFlight: Promise<void> | undefined;
let toasts: string[];
let savedElsewhereAfterMine: string | undefined;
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
  return { scope, body: { enabled: true, thread_enabled: true, revision: 1, used_bytes: 0, max_bytes: 100, entries: Object.fromEntries(entries) } };
};

let recounts = 0;
beforeEach(() => {
  recounts = 0;
  saved = { text: "saved text", prompt: "saved prompt", memories: { "": { a: "memory a", b: "memory b" }, p1: {} } };
  writes = [];
  listeners = {};
  inFlight = undefined;
  toasts = [];
  savedElsewhereAfterMine = undefined;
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
      }),
    {},
  );
  const chat: Props = {
    getPromptVariablesError: () => null,
    forgetAgentsMd: () => {},
    refreshContextUsage: async () => void recounts++,
    useGlobalSystemPromptStore: promptStore,
    SystemPromptEditorDialog: "SystemPromptEditorDialog",
    useChatRuntimeStore: (select: any) => select({ activeThreadId: null, incognito: false, loadedContextLength: 4096 }),
  };
  const known: Props = {
    "../hooks/use-device-settings-sync": {
      refreshGlobalPrompt: async () => {},
      saveGlobalPrompt: async (value: {systemPrompt?: string}, base: {systemPrompt: string}) => {
        writes.push(value);
        await inFlight;
        if (value.systemPrompt !== undefined) {
          if (base.systemPrompt !== saved.prompt) return { systemPrompt: saved.prompt, systemVariables: "" };
          saved.prompt = value.systemPrompt;
        }
        return null;
      },
    },
    react,
    zustand: { create: zustandCreate },
    "react/jsx-runtime": jsxRuntime,
    "@/i18n": { useT: () => t },
    "@/lib/utils": { cn: () => "" },
    "@/lib/repeated-click": repeatedClick,
    "@/lib/toast": { toast: { success: (text: string) => toasts.push(text) } },
    "@/lib/navigation-nonce": { createNavigationNonce: () => String(Math.random()) },
    "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT, AUTH_SESSION_MARK_KEY: SESSION_MARK },
    "@/features/chat": chat,
    "@/features/chat/api/chat-api": { listChatProjects: async () => projects },
    "../hooks/use-server-setting": loadWithStubs(new URL("hooks/use-server-setting.ts", SETTINGS), { react }),
    "./learned-memory-section": { LearnedMemorySection: "LearnedMemorySection" },
    "../lib/chat-memory-size": { chatMemoryBytes: (s: string) => s.length, normaliseChatMemory: (s: string) => s.trim() },
    "../stores/settings-dialog-store": {
      useSettingsDialogStore: (select: any) => select({ scrollTarget: null, memoryScopeRequested: null }),
    },
    "../api/chat-memory": loadWithStubs(new URL("api/chat-memory.ts", SETTINGS), {
      "@/features/auth": {
        authFetch: async (_url: string, init?: { body: string }) => {
          if (init) {
            const patch = JSON.parse(init.body);
            writes.push(patch);
            await inFlight;
            if (patch.base_text !== undefined && ![patch.base_text.trim(), patch.text.trim()].includes(saved.text.trim())) return { ok: false, status: 409 };
            saved.text = savedElsewhereAfterMine ?? patch.text ?? saved.text;
          }
          return { ok: true, status: 200, json: async () => ({ enabled: true, text: saved.text, path: "", max_bytes: 100, locked_by_environment: false }) };
        },
      },
      "@/lib/format-fastapi-error": { readFastApiError: async (_res: unknown, fallback: string) => fallback },
    }),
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

test("editing a draft that now matches the saved prompt uses the synchronized base", async () => {
  const view = await reopen(sections.prompt);
  await view.type("matching");
  saved.prompt = "matching";
  await view.settle();
  assert.equal(view.enabled("save"), false);
  await view.type("further edit");
  await view.click("save");
  assert.equal(saved.prompt, "further edit");
});

test("editing a refreshed prompt back to its previous text with a variables draft", async () => {
  let view = await reopen(sections.prompt);
  view.find("SystemPromptEditorDialog")[0].props.onDraftChange({ systemVariables: "{}" });
  await view.settle();
  view.close();
  saved.prompt = "new text";
  view = await reopen(sections.prompt);
  assert.equal(view.text(), "new text");
  await view.type("saved prompt");
  await view.click("save");
  assert.equal(saved.prompt, "saved prompt");
  assert.equal(view.has("cancel"), false);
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

test("editing variables in the reopened dialog keeps the submitted inline prompt", async () => {
  const first = await reopen(sections.prompt);
  await first.type("submitted");
  const finish = holdSave();
  await first.click("save");
  first.close();
  const next = await reopen(sections.prompt);
  const editor = () => next.find("SystemPromptEditorDialog")[0].props;
  const over = { systemPrompt: editor().systemPrompt, systemVariables: "" };
  assert.equal(over.systemPrompt, "submitted");
  editor().onDraftChange({ over, systemVariables: "{}" });
  await next.settle();
  finish();
  await next.settle();
  editor().onOpenChange(false);
  await next.settle();
  await next.click("save");
  assert.equal(saved.prompt, "submitted");
  assert.deepEqual(writes.at(-1), { systemVariables: "{}" });
});

test("a reopened prompt draft can revert a completed save", async () => {
  const first = await reopen(sections.prompt);
  await first.type("submitted");
  const finish = holdSave();
  await first.click("save");
  first.close();
  const next = await reopen(sections.prompt);
  await next.type("new draft");
  finish();
  await next.settle();
  assert.equal(saved.prompt, "submitted");
  assert.equal(recounts, 1);
  await next.type("saved prompt");
  await next.click("save");
  assert.equal(saved.prompt, "saved prompt");
  assert.equal(next.has("cancel"), false);
});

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

for (const [where, meanwhile] of [
  ["left open", async (view: Awaited<ReturnType<typeof reopen>>) => view],
  ["closed, opened again and typed on", async (view: Awaited<ReturnType<typeof reopen>>) => {
    view.close();
    const again = await reopen(sections.instructions);
    await again.type("typed on");
    return again;
  }],
  ["used for the switch", async (view: Awaited<ReturnType<typeof reopen>>) => {
    view.find("Switch")[0].props.onCheckedChange(false);
    await view.settle();
    return view;
  }],
] as const) {
  test(`instructions: with Settings ${where}, newer text is not overwritten unseen`, async () => {
    let view = await reopen(sections.instructions);
    await view.type("typed");
    saved.text = "from another window";
    view = await meanwhile(view);
    const typed = view.text();
    await view.click("save");
    assert.equal(saved.text, "from another window");
    assert.equal(view.text(), typed);
    assert.equal(view.text(1), "from another window");

    view.close();
    saved.text = "changed once more";
    view = await reopen(sections.instructions);
    assert.equal(view.text(1), "changed once more");
    saved.text = "changed behind the notice";
    await view.click("save");
    assert.equal(saved.text, "changed behind the notice");
    assert.equal(view.text(1), "changed behind the notice");
    assert.deepEqual(toasts, [], "a refused save must not say it was saved");
    await view.click("save");
    assert.equal(saved.text, typed);
    assert.equal(view.find("Textarea").length, 1);
    assert.deepEqual(toasts, ["saved"]);
  });
}

test("instructions: Cancel after a refused save takes the newer text, and the next save works", async () => {
  const view = await reopen(sections.instructions);
  await view.type("typed");
  saved.text = "from another window";
  await view.click("save");
  await view.click("cancel");
  assert.equal(view.text(), "from another window");
  assert.equal(view.find("Textarea").length, 1);
  await view.type("from another window, and mine");
  assert.equal(view.find("Textarea").length, 1);
  await view.click("save");
  assert.equal(saved.text, "from another window, and mine");
});

test("instructions: the notice goes away once the box holds the saved text", async () => {
  const view = await reopen(sections.instructions);
  await view.type("typed");
  saved.text = "from another window\n";
  await view.click("save");
  await view.type("from another window");
  assert.equal(view.find("Textarea").length, 1);
  assert.equal(view.has("cancel"), false);
  await view.type("from another window, and mine");
  await view.click("save");
  assert.equal(saved.text, "from another window, and mine");
});

test("instructions: editing a draft already saved elsewhere starts from the displayed text", async () => {
  const view = await reopen(sections.instructions);
  await view.type("same edit");
  view.close();
  saved.text = "same edit\n";
  const again = await reopen(sections.instructions);
  assert.equal(again.enabled("save"), false);
  await again.type("same edit, continued");
  await again.click("save");
  assert.equal(saved.text, "same edit, continued");
});

test("instructions: text saved elsewhere right after this save is not overwritten unseen", async () => {
  const view = await reopen(sections.instructions);
  await view.type("typed");
  const finish = holdSave();
  await view.click("save");
  await view.type("typed since");
  savedElsewhereAfterMine = "from another window";
  finish();
  await view.settle();
  await view.click("save");
  assert.equal(saved.text, "from another window");
  assert.equal(view.text(1), "from another window");
});

test("instructions: text typed during a save can be saved after it", async () => {
  const view = await reopen(sections.instructions);
  await view.type("typed");
  const finish = holdSave();
  await view.click("save");
  await view.type("typed since");
  finish();
  await view.settle();
  await view.click("save");
  assert.equal(saved.text, "typed since");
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

test("a conflicting global prompt save keeps the draft and shows the other saved text", async () => {
  let view = await reopen(sections.prompt);
  await view.type("Mine");
  view.close();
  saved.prompt = "Newer";
  view = await reopen(sections.prompt);
  await view.click("save");
  assert.equal(saved.prompt, "Newer");
  assert.equal(view.text(), "Mine");
  assert.equal(view.find("Textarea")[1].props.value, "Newer");
  assert.equal(recounts, 1);
  await view.click("save");
  assert.equal(saved.prompt, "Mine");
});
