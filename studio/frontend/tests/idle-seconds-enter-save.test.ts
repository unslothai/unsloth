// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as SectionModule from "../src/features/settings/components/model-auto-switch-section.tsx";
import { type StubElement, loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

const UNSAVED = "settings.general.modelAutoSwitch.idleUnsaved";
const PAUSED = "settings.general.modelAutoSwitch.mediaIdlePaused";
const IDLE_ERROR = "settings.general.modelAutoSwitch.idleError";

Object.assign(globalThis, { window: new EventTarget() });

const Input = () => null;
const Switch = () => null;
const SettingsRow = () => null;
let slots: { value: unknown }[] = [];
let cursor = 0;
let mounting = false;
let puts: Record<string, unknown>[] = [];
let stored: Record<string, unknown> = {};
let hold: Promise<void> | null = null;

const react = {
  useState<T>(initial: T) {
    const slot = (slots[cursor++] ??= { value: initial });
    return [slot.value, (next: T) => { slot.value = next; }];
  },
  useEffect(effect: () => void) {
    if (mounting) effect();
  },
  useEffectEvent: <T>(handler: T) => handler,
  useRef<T>(initial: T) {
    return (slots[cursor++] ??= { value: { current: initial } }).value;
  },
};

const section = loadWithStubs<typeof SectionModule>(
  new URL("../src/features/settings/components/model-auto-switch-section.tsx", import.meta.url),
  {
    react,
    "react/jsx-runtime": stubJsxRuntime(),
    "@/components/ui/button": { Button: () => null },
    "@/components/ui/input": { Input },
    "@/components/ui/switch": { Switch },
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/utils": { cn: (...values: unknown[]) => values.filter(Boolean).join(" ") },
    "../api/openai-auto-switch": {
      AUTO_SWITCH_UPDATED_EVENT: "settings-updated",
      loadOpenAIAutoSwitchSettings: async () => ({ ...stored }),
      updateOpenAIAutoSwitchSettings: async (update: Record<string, unknown>) => {
        puts.push(update);
        await hold;
        stored = { ...stored, ...update };
        return { ...stored };
      },
    },
    "../hooks/use-server-setting": loadWithStubs(
      new URL("../src/features/settings/hooks/use-server-setting.ts", import.meta.url),
      { react },
    ),
    "./settings-row": { SettingsRow },
    "./settings-section": { SettingsSection: () => null },
  },
);

const flush = () => new Promise((resolve) => setImmediate(resolve));

function walk(node: unknown, found: StubElement[] = []): StubElement[] {
  if (Array.isArray(node)) {
    for (const child of node) walk(child, found);
  } else if (node && typeof node === "object" && "props" in node) {
    const element = node as StubElement;
    found.push(element);
    walk(element.props.children, found);
    walk(element.props.below, found);
  }
  return found;
}

function mount(component: (props: Record<string, never>) => unknown) {
  slots = [];
  const render = () => {
    cursor = 0;
    return walk(component({}));
  };
  mounting = true;
  render();
  mounting = false;
  return {
    input() {
      const element = render().find((node) => node.type === Input);
      assert.ok(element);
      return element.props as {
        value: string;
        onChange: (event: { target: { value: string } }) => void;
        onKeyDown?: (event: { key: string; nativeEvent: { isComposing: boolean } }) => void;
      };
    },
    toggle(label: string) {
      const row = render().find((node) => node.type === SettingsRow && node.props.label === label);
      const found = walk(row).find((node) => node.type === Switch);
      assert.ok(found);
      return found.props.onCheckedChange as (on: boolean) => void;
    },
    shows: (text: string) => render().some((node) => node.props.children === text),
  };
}

function type(view: ReturnType<typeof mount>, value: string) {
  view.input().onChange({ target: { value } });
}

function press(view: ReturnType<typeof mount>, key = "Enter", isComposing = false) {
  view.input().onKeyDown?.({ key, nativeEvent: { isComposing } });
}

async function chat(seconds: number) {
  puts = [];
  hold = null;
  stored = { enabled: true, autoUnloadIdleSeconds: seconds, mediaAutoUnloadIdleSeconds: 0 };
  const view = mount(section.ModelAutoSwitchSection);
  await flush();
  return view;
}

test("Enter saves the chat idle field", async () => {
  const view = await chat(60);
  type(view, "0");
  press(view);
  await flush();
  assert.deepEqual(puts, [{ autoUnloadIdleSeconds: 0 }]);
  assert.equal(view.input().value, "0");
  assert.equal(view.shows(UNSAVED), false);
});

test("Enter on an invalid value shows the error and writes nothing", async () => {
  const view = await chat(60);
  type(view, "30");
  press(view);
  await flush();
  assert.deepEqual(puts, []);
  assert.equal(view.shows(IDLE_ERROR), true);
});

test("Enter that confirms an IME composition saves nothing", async () => {
  const view = await chat(60);
  type(view, "0");
  press(view, "Enter", true);
  await flush();
  assert.deepEqual(puts, []);
});

test("other keys save nothing", async () => {
  const view = await chat(60);
  type(view, "0");
  press(view, "Tab");
  await flush();
  assert.deepEqual(puts, []);
});

test("the row says when the typed value is not the saved one", async () => {
  const view = await chat(60);
  assert.equal(view.shows(UNSAVED), false);
  type(view, "0");
  assert.equal(view.shows(UNSAVED), true);
  type(view, "060");
  assert.equal(view.shows(UNSAVED), false);
});

test("the unsaved note stays away while the save is running", async () => {
  const view = await chat(60);
  let release = () => {};
  hold = new Promise((resolve) => { release = resolve; });
  type(view, "0");
  press(view);
  assert.equal(view.shows(UNSAVED), false);
  release();
  await flush();
  assert.equal(view.shows(UNSAVED), false);
});

test("Enter while a save is running writes nothing more", async () => {
  const view = await chat(60);
  let release = () => {};
  hold = new Promise((resolve) => { release = resolve; });
  type(view, "0");
  press(view);
  press(view);
  press(view);
  release();
  await flush();
  assert.equal(puts.length, 1);
});

test("the chat idle field saves with the request switch off and leaves the switch alone", async () => {
  await chat(0);
  stored.enabled = false;
  const off = mount(section.ModelAutoSwitchSection);
  await flush();
  type(off, "600");
  press(off);
  await flush();
  assert.deepEqual(puts, [{ autoUnloadIdleSeconds: 600 }]);
});

test("the request switch saves nothing but itself, not a typed idle time", async () => {
  const view = await chat(60);
  type(view, "600");
  view.toggle("settings.general.modelAutoSwitch.enable")(false);
  await flush();
  assert.deepEqual(puts, [{ enabled: false }]);
  assert.equal(view.input().value, "600");
  assert.equal(view.shows(UNSAVED), true);
});

test("the chat row says when Keep model in GPU memory holds its idle time", async () => {
  const view = await chat(60);
  assert.equal(view.shows(PAUSED), true);
  stored.idleUnloadActive = true;
  window.dispatchEvent(new Event("settings-updated"));
  await flush();
  assert.equal(view.shows(PAUSED), false);
});

for (const [kind, field, value] of [
  ["chat", "autoUnloadIdleSeconds", "60"],
  ["media", "mediaAutoUnloadIdleSeconds", "120"],
] as const) {
  test(`the System row saves the ${kind} idle field alone`, async () => {
    puts = [];
    hold = null;
    stored = { enabled: false, autoUnloadIdleSeconds: 60, mediaAutoUnloadIdleSeconds: 120 };
    const Row = section.IdleUnloadRow;
    const view = mount(() => {
      const element = section.IdleUnloadSetting({ kind }) as unknown as StubElement;
      assert.equal(element.type, Row);
      return Row(element.props as Parameters<typeof Row>[0]);
    });
    await flush();
    assert.equal(view.input().value, value);
    type(view, "0");
    press(view);
    await flush();
    assert.deepEqual(puts, [{ [field]: 0 }]);
  });
}

test("a settings change refreshes the idle field and preserves an unsaved edit", async () => {
  const view = await chat(60);
  stored.autoUnloadIdleSeconds = 120;
  window.dispatchEvent(new Event("settings-updated"));
  await flush();
  assert.equal(view.input().value, "120");
  type(view, "180");
  stored.autoUnloadIdleSeconds = 240;
  window.dispatchEvent(new Event("settings-updated"));
  await flush();
  assert.equal(view.input().value, "180");
});
