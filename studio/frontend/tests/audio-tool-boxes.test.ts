// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

installLocalStorageFake();
registerBundlerResolver();
const { useAudioEditStore } = await import(
  "../src/features/audio/stores/audio-edit-store.ts"
);
const lastPrompt = await import("../src/lib/last-prompt.ts");
const toolsModule = await import("../src/features/audio/simple/tools.ts");

const boxes = loadWithStubs<{
  EditChips: (props: unknown) => unknown;
  SpeechHintBanner: (props: unknown) => unknown;
  useLyrics: (song: unknown) => {
    shown: boolean;
    text: string;
    toggle: () => void;
  };
}>(
  new URL("../src/features/audio/simple/tool-boxes.tsx", import.meta.url),
  loose({
    react,
    "react/jsx-runtime": jsxRuntime,
    "@/lib/last-prompt": lastPrompt,
    "../stores/audio-edit-store": { useAudioEditStore },
  }),
);

const intentStripModule = loadWithStubs<{
  IntentStrip: (props: unknown) => unknown;
}>(
  new URL("../src/features/audio/simple/intent-strip.tsx", import.meta.url),
  loose({
    react,
    "react/jsx-runtime": jsxRuntime,
    "./tools": toolsModule,
  }),
);

const toolJumpModule = loadWithStubs<{
  ToolJump: (props: unknown) => unknown;
}>(
  new URL("../src/features/audio/simple/tool-jump.tsx", import.meta.url),
  loose({
    react,
    "react/jsx-runtime": jsxRuntime,
    "./tools": toolsModule,
  }),
);

test("lyrics that were put away come back, also after a reload", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let lyrics = "[Verse]\nTwo hours of work";
  const visit = async () => {
    let song = {} as ReturnType<typeof boxes.useLyrics>;
    const view = open(() => {
      song = boxes.useLyrics({
        rule: null,
        lyrics,
        onLyrics: (next: string) => {
          lyrics = next;
        },
      });
      return null;
    });
    await view.settle();
    const toggle = async () => {
      song.toggle();
      await view.settle();
      return song.shown;
    };
    return { toggle };
  };
  const before = await visit();
  assert.equal(await before.toggle(), false);
  assert.equal(lyrics, "");
  const after = await visit();
  assert.equal(await after.toggle(), true);
  assert.equal(lyrics, "[Verse]\nTwo hours of work");
});

test("SpeechHintBanner renders and triggers its action when a hint is present", async () => {
  let triggered = 0;
  const empty = open(boxes.SpeechHintBanner, () => ({ hint: null }));
  await empty.settle();
  assert.equal(empty.find("button").length, 0);

  const active = open(boxes.SpeechHintBanner, () => ({
    hint: {
      label: "A voice for each",
      title: "Give everyone in it their own voice",
      voice: null,
      run: () => {
        triggered += 1;
      },
    },
  }));
  await active.settle();
  const [button] = active.find("button");
  assert.ok(button);
  button.props.onClick();
  assert.equal(triggered, 1);
});

test("IntentStrip renders a single-tabstop speech mode radiogroup with arrow navigation", async () => {
  const picked: string[] = [];
  const view = open(intentStripModule.IntentStrip, () => ({
    value: "speak",
    label: "Speech modes",
    onPick: (id: string) => picked.push(id),
  }));
  await view.settle();
  const group = view.find("div").find((node) => node.props.role === "radiogroup");
  assert.ok(group);
  assert.equal(group.props["aria-label"], "Speech modes");
  const buttons = view.find("button");
  assert.equal(buttons.length, 4);
  assert.equal(buttons[0].props.role, "radio");
  assert.equal(buttons[0].props["aria-checked"], true);
  assert.equal(buttons[0].props.tabIndex, 0);
  assert.equal(buttons[1].props["aria-checked"], false);
  assert.equal(buttons[1].props.tabIndex, -1);
  assert.equal(buttons[2].props["aria-checked"], false);
  assert.equal(buttons[3].props["aria-checked"], false);
  buttons[1].props.onClick();
  buttons[2].props.onClick();
  assert.deepEqual(picked, ["story", "podcast"]);

  let prevented = false;
  group.props.onKeyDown({
    key: "ArrowRight",
    preventDefault: () => {
      prevented = true;
    },
  });
  assert.equal(prevented, true);
  assert.deepEqual(picked, ["story", "podcast", "story"]);

  group.props.onKeyDown({
    key: "ArrowLeft",
    preventDefault: () => {},
  });
  assert.deepEqual(picked, ["story", "podcast", "story", "clone"]);

  group.props.onKeyDown({
    key: "End",
    preventDefault: () => {},
  });
  assert.deepEqual(picked, ["story", "podcast", "story", "clone", "clone"]);

  let altPrevented = false;
  group.props.onKeyDown({
    key: "ArrowLeft",
    altKey: true,
    preventDefault: () => {
      altPrevented = true;
    },
  });
  assert.equal(altPrevented, false);
  assert.equal(picked.length, 5);
});

test("ToolJump guards Mod+K against collisions, modifiers, IME, and closes when inactive", async (t) => {
  const prevWindow = globalThis.window;
  const listeners: { type: string; fn: (e: unknown) => void; capture: boolean }[] = [];
  globalThis.window = {
    addEventListener: (type: string, fn: (e: unknown) => void, capture = false) => {
      listeners.push({ type, fn, capture: Boolean(capture) });
    },
    removeEventListener: (type: string, fn: (e: unknown) => void, capture = false) => {
      const idx = listeners.findIndex(
        (l) => l.type === type && l.fn === fn && l.capture === Boolean(capture),
      );
      if (idx >= 0) listeners.splice(idx, 1);
    },
  } as unknown as Window & typeof globalThis;
  t.after(() => {
    globalThis.window = prevWindow;
  });

  const picked: string[] = [];
  let active = true;
  const view = open(toolJumpModule.ToolJump, () => ({
    active,
    current: "speak",
    onPick: (id: string) => picked.push(id),
  }));
  await view.settle();

  assert.equal(listeners.length, 1);
  assert.equal(listeners[0].capture, true);
  assert.equal(view.find("Dialog")[0].props.open, false);

  // Shift/Alt combos and already-prevented events do not open ToolJump.
  let prevented = false;
  listeners[0].fn({
    ctrlKey: true,
    shiftKey: true,
    key: "k",
    code: "KeyK",
    preventDefault: () => {
      prevented = true;
    },
    stopPropagation: () => {},
  });
  await view.settle();
  assert.equal(prevented, false);
  assert.equal(view.find("Dialog")[0].props.open, false);

  // IME Process / keyCode 229 on window Mod+K does not fall through to event.code === KeyK.
  listeners[0].fn({
    ctrlKey: true,
    metaKey: false,
    altKey: false,
    shiftKey: false,
    isComposing: false,
    key: "Process",
    keyCode: 229,
    code: "KeyK",
    preventDefault: () => {
      prevented = true;
    },
    stopPropagation: () => {},
  });
  await view.settle();
  assert.equal(prevented, false);
  assert.equal(view.find("Dialog")[0].props.open, false);

  // Dvorak Ctrl/Cmd+V (physical KeyK typing "v") does not hijack Paste.
  listeners[0].fn({
    ctrlKey: true,
    metaKey: false,
    altKey: false,
    shiftKey: false,
    key: "v",
    code: "KeyK",
    preventDefault: () => {
      prevented = true;
    },
    stopPropagation: () => {},
  });
  await view.settle();
  assert.equal(prevented, false);
  assert.equal(view.find("Dialog")[0].props.open, false);

  // Open alertdialog/dialog blocks ToolJump shortcut.
  const prevDoc = globalThis.document;
  globalThis.document = {
    querySelector: (sel: string) => (sel.includes("alertdialog") ? {} : null),
    activeElement: null,
  } as unknown as Document;
  listeners[0].fn({
    ctrlKey: true,
    metaKey: false,
    altKey: false,
    shiftKey: false,
    key: "k",
    code: "KeyK",
    preventDefault: () => {
      prevented = true;
    },
    stopPropagation: () => {},
  });
  globalThis.document = prevDoc;
  await view.settle();
  assert.equal(prevented, false);
  assert.equal(view.find("Dialog")[0].props.open, false);

  // Clean Mod+K opens ToolJump and prevents bubbling to global ChatSearchDialog.
  let stopped = false;
  listeners[0].fn({
    ctrlKey: true,
    metaKey: false,
    altKey: false,
    shiftKey: false,
    key: "k",
    code: "KeyK",
    preventDefault: () => {
      prevented = true;
    },
    stopPropagation: () => {
      stopped = true;
    },
  });
  await view.settle();
  assert.equal(prevented, true);
  assert.equal(stopped, true);
  assert.equal(view.find("Dialog")[0].props.open, true);

  // IME Enter inside the filter input does not pick a tool.
  const [input] = view.find("input");
  let imePrevented = false;
  input.props.onKeyDown({
    key: "Enter",
    keyCode: 229,
    nativeEvent: { isComposing: true },
    preventDefault: () => {
      imePrevented = true;
    },
  });
  await view.settle();
  assert.equal(imePrevented, false);
  assert.deepEqual(picked, []);

  // Navigating away (active=false) closes the portaled dialog and keeps it closed on return.
  active = false;
  await view.settle();
  assert.equal(view.find("Dialog")[0].props.open, false);
  active = true;
  await view.settle();
  assert.equal(view.find("Dialog")[0].props.open, false);
  view.close();
});
