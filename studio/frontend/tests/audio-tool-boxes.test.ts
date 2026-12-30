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

let chord = {} as {
  id: string;
  run: () => void;
  options: { enabled: boolean; claims: () => boolean };
};
let modalOpen = false;
const toolJumpModule = loadWithStubs<{
  ToolJump: (props: unknown) => unknown;
}>(
  new URL("../src/features/audio/simple/tool-jump.tsx", import.meta.url),
  loose({
    react,
    "react/jsx-runtime": jsxRuntime,
    "./tools": toolsModule,
    "@/lib/surface-registry": { MODAL_SURFACE: "modal", hasTrackedSurface: () => modalOpen },
    "@/features/settings": {
      useShortcutLabel: () => "Ctrl+Shift+K",
      useShortcut: (id: string, run: () => void, options: (typeof chord)["options"]) => {
        chord = { id, run, options };
      },
    },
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

test("ToolJump opens from its own shortcut, gives way to other dialogs and closes when inactive", async (t) => {
  const page = globalThis.document;
  const focused: string[] = [];
  const body = {};
  const composer = { isConnected: true, focus: () => focused.push("composer") };
  const doc = { body, activeElement: composer as object };
  globalThis.document = doc as unknown as Document;
  t.after(() => {
    globalThis.document = page;
  });
  const picked: string[] = [];
  let active = true;
  const view = open(toolJumpModule.ToolJump, () => ({
    active,
    current: "speak",
    onPick: (id: string) => picked.push(id),
  }));
  const shown = () => view.find("Dialog")[0].props.open;
  await view.settle();
  view.find("button")[0].props.ref.current = { focus: () => focused.push("button") };
  assert.equal(chord.id, "openAudioTools");
  assert.equal(chord.options.claims(), true);
  modalOpen = true;
  assert.equal(chord.options.claims(), false);
  modalOpen = false;

  chord.run();
  await view.settle();
  assert.equal(shown(), true);
  modalOpen = true;
  assert.equal(chord.options.claims(), true, "its own dialog must not block closing it");
  modalOpen = false;
  chord.run();
  await view.settle();
  assert.equal(shown(), false);

  const dismissed = () =>
    view.find("DialogContent")[0].props.onCloseAutoFocus({ preventDefault: () => undefined });
  doc.activeElement = body;
  dismissed();
  composer.isConnected = false;
  dismissed();
  doc.activeElement = {};
  dismissed();
  assert.deepEqual(focused, ["composer", "button"]);

  chord.run();
  await view.settle();
  const items = view.find("CommandItem");
  assert.equal(items.length, toolsModule.ALL_AUDIO_TOOLS.length);
  assert.equal(new Set(items.map(({ props }) => props.value)).size, items.length);
  items.find(({ props }) => props.value === "Make a podcast")?.props.onSelect();
  await view.settle();
  assert.deepEqual(picked, ["podcast"]);
  assert.equal(shown(), false);

  chord.run();
  active = false;
  await view.settle();
  assert.equal(shown(), false);
  assert.equal(chord.options.enabled, false);
  active = true;
  await view.settle();
  assert.equal(shown(), false);
  view.close();
});

test("the tool filter needs every word, in any order", () => {
  const { matchesTool } = toolsModule;
  assert.equal(matchesTool("Split a song", "stems split", ["vocals stems"]), 1);
  assert.equal(matchesTool("Split a song", "split podcast", ["vocals stems"]), 0);
});
