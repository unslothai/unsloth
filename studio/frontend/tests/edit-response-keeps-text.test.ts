// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { open, type Props, react, zustandCreate } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

const SIGNED_OUT = "unsloth:auth-session-cleared";
const THREAD = readSrc("components/assistant-ui/thread.tsx");
const [, body] = THREAD.split("\nconst AssistantMessage: FC = () => {", 2);
const { outputText } = ts.transpileModule(`const AssistantMessage = () => {${body.split("\n};", 1)[0]}\n};`, {
  fileName: "thread.tsx",
  compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.React, jsxFactory: "h", jsxFragmentFactory: "Fragment" },
});
const h = (type: unknown, props: Props | null, ...children: unknown[]) => ({ type, props: { ...props, children } });

type Reply = { id: string; content: string };
let world: ReturnType<typeof makeWorld>;

function makeWorld() {
  const listeners: Record<string, () => void> = {};
  Object.assign(globalThis, { window: { addEventListener: (type: string, run: () => void) => (listeners[type] = run) } });
  const drafts = loadWithStubs<Props>(new URL("../src/stores/window-drafts.ts", import.meta.url), {
    react,
    zustand: { create: zustandCreate },
    "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT, AUTH_SESSION_MARK_KEY: "mark" },
  });
  const chat = zustandCreate((set) => ({
    incognito: false,
    editingMessageId: null,
    setEditingMessageId: (id: string | null) => set({ editingMessageId: id }),
  }));
  const reply = (id: string): Reply => ({ id, content: `answer ${id}` });
  const chats: Record<string, Reply[]> = { lisbon: [reply("a"), reply("b")], porto: [reply("c")] };
  const shown = { chat: "lisbon", saves: true };
  let at = "";
  const message = () => ({ ...chats[shown.chat].find(({ id }) => id === at)!, metadata: {} });
  const scope: Props = {
    ...react, ...drafts, h,
    useT: () => (key: string) => key,
    useInClawThread: () => false,
    useClawBubbles: () => false,
    useIsClawJobNotice: () => false,
    cn: (...names: unknown[]) => names.filter(Boolean).join(" "),
    translate: String,
    toast: { error() {} },
    console: { error() {} },
    setTimeout: () => 0,
    isModEnter: (event: Props) => event.key === "Enter" && event.ctrlKey,
    useAui: () => ({ threadListItem: () => ({ getState: () => ({ remoteId: shown.chat }) }) }),
    useAuiState: (select: (state: Props) => unknown) => select({ message: message() }),
    useChatRuntimeStore: chat,
    useResearchRunStore: (select: (state: Props) => unknown) => select({ sessions: {} }),
    useActionBarFocusReveal: () => ({ ref: { current: null } }),
    useAdjustForContentInsertedAbove: () => {},
    useMarkdownPaste: (setText: (next: string) => void) => ({ onPaste: setText }),
    getResearchRunId: () => null,
    extractTaggedText: String,
    updateThreadMessage: async ({ messageId, newText }: Props) => {
      if (!shown.saves) throw new Error("offline");
      setAnswer(messageId, newText);
    },
    ResearchMessageRunIdContext: { Provider: "Provider" },
    MessagePrimitive: { Root: "Root", Parts: "Parts" },
  };
  const AssistantMessage = new Function("scope", `with (scope) { ${outputText}; return AssistantMessage; }`)(
    new Proxy(scope, {
      has: (_target, name) => typeof name === "string" && (name in scope || !(name in globalThis)),
      get: (_target, name) => (typeof name === "symbol" ? undefined : name in scope ? scope[name] : name),
    }),
  );
  function setAnswer(id: string, text: string) {
    for (const each of Object.values(chats).flat()) if (each.id === id) each.content = text;
  }
  const Row = ({ id }: Props) => {
    at = id;
    return AssistantMessage();
  };
  const view = open(() => chats[shown.chat].map(({ id }) => ({ type: Row, props: { id }, key: `${shown.chat}:${id}` })));
  let box: (Props & { value: string }) | null = null;
  const settle = async () => {
    await view.settle();
    const [element] = view.find("textarea");
    if (!element) return void (box = null);
    const { ref, value, defaultValue } = element.props;
    if (box?.ref !== ref) box = { ref, value: value ?? defaultValue, style: {} };
    else if (value !== undefined) box!.value = value;
    ref.current = box;
  };
  const props = () => view.find("textarea")[0].props;
  return {
    listeners, shown, setAnswer,
    text: () => box?.value ?? null,
    edit: async (id: string) => {
      chat.getState().setEditingMessageId(id);
      await settle();
    },
    go: async (name: string) => {
      shown.chat = name;
      await settle();
    },
    type: async (value: string) => {
      box!.value = value;
      props().onChange?.({ target: box, currentTarget: box });
      props().onInput?.({ target: box, currentTarget: box });
      await settle();
    },
    paste: async (value: string) => {
      props().onPaste(value);
      await settle();
    },
    press: async (key: string, ctrlKey = false) => {
      props().onKeyDown({ key, ctrlKey, stopPropagation() {} });
      await settle();
    },
    click: async (label: string) => {
      await view.click(label);
      await settle();
    },
  };
}

beforeEach(async () => {
  world = makeWorld();
  await world.edit("a");
  assert.equal(world.text(), "answer a");
});

test("text typed into Edit response is still in the open box after a visit to another chat", async () => {
  await world.type("rewritten");
  await world.go("porto");
  assert.equal(world.text(), null);
  await world.go("lisbon");
  assert.equal(world.text(), "rewritten");
  await world.paste("rewritten, pasted");
  await world.go("porto");
  await world.go("lisbon");
  assert.equal(world.text(), "rewritten, pasted");
});

test("each answer keeps its own text when Edit response is pressed on another one", async () => {
  await world.type("first");
  await world.edit("b");
  assert.equal(world.text(), "answer b");
  await world.type("second");
  await world.go("porto");
  await world.edit("c");
  assert.equal(world.text(), "answer c");
  await world.go("lisbon");
  await world.edit("a");
  assert.equal(world.text(), "first");
  await world.edit("b");
  assert.equal(world.text(), "second");
});

for (const [how, close] of [
  ["Cancel", () => world.click("common.cancel")],
  ["Escape", () => world.press("Escape")],
] as const) {
  test(`${how} drops the text`, async () => {
    await world.type("rewritten");
    await close();
    assert.equal(world.text(), null);
    await world.edit("a");
    assert.equal(world.text(), "answer a");
  });
}

test("a saved text does not come back, one that could not be saved does", async () => {
  world.shown.saves = false;
  await world.type("rewritten");
  await world.click("common.save");
  assert.equal(world.text(), null);
  await world.edit("a");
  assert.equal(world.text(), "rewritten");

  world.shown.saves = true;
  await world.press("Enter", true);
  world.setAnswer("a", "answer a");
  await world.edit("a");
  assert.equal(world.text(), "answer a");
});

test("text typed over an answer that has changed since does not cover the new one", async () => {
  await world.type("rewritten");
  await world.go("porto");
  world.setAnswer("a", "answer a, continued");
  await world.go("lisbon");
  assert.equal(world.text(), "answer a, continued");
});

test("signing out drops the text", async () => {
  await world.type("private");
  await world.go("porto");
  world.listeners[SIGNED_OUT]();
  await world.go("lisbon");
  assert.equal(world.text(), "answer a");
});
