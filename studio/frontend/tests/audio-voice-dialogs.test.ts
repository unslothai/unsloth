// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type Props,
  jsxRuntime,
  open,
  react,
} from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const named = (own: object = {}) =>
  new Proxy(own, {
    get: (from, name) =>
      name in from ? Reflect.get(from, name) : String(name),
  });
const load = (path: string, stubs: Record<string, unknown> = {}) =>
  loadWithStubs<Record<string, (props: Props) => unknown>>(
    new URL(`../src/features/audio/${path}`, import.meta.url),
    new Proxy(
      {
        react,
        "react/jsx-runtime": jsxRuntime,
        "@/lib/utils": { cn: () => "" },
        ...stubs,
      } as Record<string, unknown>,
      {
        has: () => true,
        get: (from, name) => (name in from ? from[String(name)] : named()),
      },
    ),
  );

test("voice avatars keep the first complete character in both art styles", async () => {
  for (const plain of [true, false]) {
    const { Voice } = load("simple/look.tsx", {
      "@/features/library/settings-store": { useLibrarySettingsStore: () => plain },
      "../records/colours": await import("../src/features/audio/records/colours.ts"),
    });
    for (const initial of ["👩‍🚀", "👋🏽", "🇳🇿", "e\u0301", "a"]) {
      const avatar = open(Voice, () => ({ name: `  ${initial} Voice`, size: 44 }));
      await avatar.settle();
      assert.equal(avatar.find("span")[0].props.children, initial.toUpperCase());
    }
  }
});

async function dialog(part: (props: Props) => unknown, props: Props) {
  let closed = 0;
  const close = () => {
    closed += 1;
  };
  const drawn = open(part, () => ({
    open: true,
    onClose: close,
    onOpenChange: close,
    ...props,
  }));
  await drawn.settle();
  const stays = (how: "onInteractOutside" | "onEscapeKeyDown") => {
    let kept = false;
    drawn.find("DialogContent")[0].props[how]({
      preventDefault: () => {
        kept = true;
      },
    });
    return kept;
  };
  return {
    ...drawn,
    stays: () => [stays("onInteractOutside"), stays("onEscapeKeyDown")],
    closed: () => closed,
  };
}

test("a press outside or Escape does not throw away a recording for a new voice", async () => {
  const { AddVoice } = load("simple/voices.tsx");
  const d = await dialog(AddVoice, { clips: [] });
  assert.deepEqual(d.stays(), [false, false]);
  const box = () => d.find("SourceBox")[0].props;
  box().onStatus({ phase: "recording", startedAt: 0 });
  await d.settle();
  assert.deepEqual(d.stays(), [true, true]);
  box().onStatus({ phase: "idle" });
  box().onChange({ kind: "input", id: "a", name: "Recording.webm" });
  await d.settle();
  assert.deepEqual(d.stays(), [true, true]);
  d.find("SaveVoiceForm")[0].props.onCancel();
  assert.equal(d.closed(), 1);
});

test("a save that ends late closes only the dialog it was started in", async () => {
  const { SaveVoiceDialog } = load("components/save-voice-dialog.tsx", {
    "../records/voice-gender": { genderIn: () => null },
    "../stores/audio-voices-store": {
      useAudioVoicesStore: Object.assign(() => false, {
        getState: () => ({ loaded: true }),
      }),
    },
  });
  for (const reopened of [false, true]) {
    let saved = () => {};
    const d = await dialog(SaveVoiceDialog, {
      mode: "edit",
      initial: { name: "Emma", transcript: "", language: "" },
      onSubmit: () =>
        new Promise<void>((done) => {
          saved = done;
        }),
    });
    const content = d.find("DialogContent")[0].props.ref ?? {};
    content.current = "first";
    d.find("form")[0].props.onSubmit({ preventDefault() {} });
    if (reopened) content.current = "second";
    saved();
    await d.settle();
    assert.equal(d.closed(), reopened ? 0 : 1);
  }
});
