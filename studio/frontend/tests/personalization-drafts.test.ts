// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type Props = Record<string, any>;
type Element = { type: unknown; props: Props; key?: string };
type Hook = { value?: any; deps?: unknown[]; cleanup?: () => void };

const SETTINGS = new URL("../src/features/settings/", import.meta.url);
const SIGNED_OUT = "unsloth:auth-session-cleared";
const SESSION_MARK = "unsloth_auth_session_mark";

let listeners: Record<string, (event: Props) => void>;
let saved: { text: string; prompt: string; memories: Record<string, Record<string, string>> };
let writes: unknown[];
let inFlight: Promise<void> | undefined;
let projects: Array<{ id: string; name: string }>;
let sections: Record<"instructions" | "prompt" | "memory", (props: Props) => Element>;

let hooks: Hook[] = [];
let cursor = 0;
let effects: Array<() => void> = [];
const hook = (init: () => any): Hook => (hooks[cursor++] ??= { value: init() });
const react = {
  useState: (init: any) => {
    const slot = hook(() => (typeof init === "function" ? init() : init));
    return [slot.value, (next: any) => (slot.value = typeof next === "function" ? next(slot.value) : next)];
  },
  useRef: (init: unknown) => hook(() => ({ current: init })).value,
  useId: () => `id${cursor}`,
  useEffect: (run: () => any, deps?: unknown[]) => {
    const slot = hook(() => undefined);
    if (slot.deps && deps?.every((dep, i) => Object.is(dep, slot.deps![i]))) return;
    slot.deps = deps;
    effects.push(() => {
      slot.cleanup?.();
      slot.cleanup = run();
    });
  },
};

function zustandCreate(init: (set: any, get: any) => any) {
  let state: any;
  const set = (patch: any) => (state = { ...state, ...(typeof patch === "function" ? patch(state) : patch) });
  state = init(set, () => state);
  return Object.assign((select: any) => select(state), { getState: () => state, setState: set });
}

function open(section: (props: Props) => Element) {
  const instances = new Map<string, Hook[]>();
  const found: Element[] = [];
  const walk = (node: any, path: string, live: Set<string>): void => {
    if (Array.isArray(node)) return node.forEach((child, i) => walk(child, `${path}.${i}`, live));
    if (!node?.type) return;
    if (typeof node.type === "function") {
      const id = `${path}<${node.type.name}:${node.key ?? ""}>`;
      live.add(id);
      if (!instances.has(id)) instances.set(id, []);
      hooks = instances.get(id)!;
      cursor = 0;
      return walk(node.type(node.props), id, live);
    }
    found.push(node);
    for (const [name, value] of Object.entries(node.props)) walk(value, `${path}.${name}`, live);
  };
  const close = (keep: Set<string>) => {
    for (const [id, slots] of instances) {
      if (keep.has(id)) continue;
      for (const slot of slots) slot.cleanup?.();
      instances.delete(id);
    }
  };
  const settle = async () => {
    for (let i = 0; i < 4; i++) {
      found.length = 0;
      const live = new Set<string>();
      walk({ type: section, props: {} }, "root", live);
      close(live);
      const run = effects;
      effects = [];
      for (const effect of run) effect();
      await new Promise((done) => setImmediate(done));
    }
  };
  const textOf = (node: any): string =>
    Array.isArray(node) ? node.map(textOf).join("") : typeof node === "string" ? node : textOf(node?.props?.children ?? "");
  const buttons = (label: string) => found.filter((e) => (e.type === "Button" || e.type === "AlertDialogAction") && textOf(e.props.children) === label);
  return {
    settle,
    close: () => close(new Set()),
    text: () => found.find((e) => e.type === "Textarea")!.props.value as string,
    type: async (value: string) => {
      found.find((e) => e.type === "Textarea")!.props.onChange({ target: { value } });
      await settle();
    },
    has: (label: string) => buttons(label).length > 0,
    enabled: (label: string) => !buttons(label)[0].props.disabled,
    click: async (label: string, nth = 0) => {
      buttons(label)[nth].props.onClick();
      await settle();
    },
    scope: () => found.find((e) => e.type === "Select")!.props.value as string,
    pickScope: async (value: string) => {
      found.find((e) => e.type === "Select")!.props.onValueChange(value);
      await settle();
    },
  };
}

async function reopen(section: (props: Props) => Element) {
  const view = open(section);
  await view.settle();
  return view;
}

const memoryState = (query: string) => {
  const scope = new URLSearchParams(query).get("project_id") ?? "";
  const entries = Object.entries(saved.memories[scope] ?? {}).map(([key, value]) => [key, { value }]);
  return { scope, body: { enabled: true, thread_enabled: true, revision: 1, used_bytes: 0, max_bytes: 100, entries: Object.fromEntries(entries) } };
};

beforeEach(() => {
  saved = { text: "saved text", prompt: "saved prompt", memories: { "": { a: "memory a", b: "memory b" }, p1: {} } };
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
  const jsx = (type: unknown, props: Props, key?: string) => ({ type, props, key });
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
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "@/i18n": { useT: () => t },
    "@/lib/utils": { cn: () => "" },
    "@/lib/toast": { toast: { success: () => {} } },
    "@/lib/navigation-nonce": { createNavigationNonce: () => String(Math.random()) },
    "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT, AUTH_SESSION_MARK_KEY: SESSION_MARK },
    "@/features/chat": chat,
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
