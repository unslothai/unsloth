// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

// Any import the test does not care about: callable, and every property is another one of these.
const anything: unknown = new Proxy(function () {}, {
  get: (_t, key) => (key === Symbol.toPrimitive ? () => "" : anything),
  apply: () => anything,
  construct: () => anything as object,
});

// The buttons render as a real <button> carrying whatever type they were given.
const ButtonStub = ({ type, children }: { type?: string; children?: React.ReactNode }) =>
  React.createElement("button", { type }, children);

function load<T>(url: URL, state: Record<string, unknown>): T {
  const store = Object.assign(<R>(select: (s: typeof state) => R) => select(state), {
    getState: () => state,
    subscribe: () => () => undefined,
  });
  const stubs: Record<string, unknown> = {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@/i18n": { useT: () => (key: string) => key },
    "@/components/ui/button": { Button: ButtonStub },
    "@/components/assistant-ui/tooltip-icon-button": { TooltipIconButton: ButtonStub },
    "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore: store },
    "../stores/chat-runtime-store": { useChatRuntimeStore: store },
  };
  return loadWithStubs<T>(url, new Proxy(stubs, { has: () => true, get: (s, k) => (k in s ? s[k as string] : anything) }));
}

// Inside the composer form, a button with no type submits it: "Back to chat" resent the last typed turn.
function submitButtons(markup: string): string[] {
  return [...markup.matchAll(/<button(?![^>]*type="button")[^>]*>/g)].map((m) => m[0]);
}

test("the voice controls in the composer never submit the composer form", () => {
  const { VoiceControlButton, VoiceMuteButton } = load<Record<string, React.FC>>(
    new URL("../src/features/chat/voice/voice-engine.tsx", import.meta.url),
    { voiceMode: "active", voiceOrbState: "listening", voiceOrbCollapsed: false, voiceMuted: false, voicePaused: false },
  );
  for (const Control of [VoiceControlButton, VoiceMuteButton]) {
    const markup = renderToStaticMarkup(React.createElement(Control));
    assert.match(markup, /<button/);
    assert.deepEqual(submitButtons(markup), []);
  }
  const collapsed = load<Record<string, React.FC>>(
    new URL("../src/features/chat/voice/voice-engine.tsx", import.meta.url),
    { voiceMode: "active", voiceOrbState: "listening", voiceOrbCollapsed: true },
  ).VoiceControlButton;
  assert.deepEqual(submitButtons(renderToStaticMarkup(React.createElement(collapsed))), []);
});

test("the side chat never mounts a second voice loop, orb or Voice row, and keeps plain dictation", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.equal((thread.match(/= useVoiceRequested\(\) && !inSideChat;/g) ?? []).length, 2);
  assert.doesNotMatch(thread, /= useVoiceRequested\(\);/);
  assert.equal((thread.match(/const voiceAvailable = voiceLoopSupported\(\) && !inSideChat;/g) ?? []).length, 2);
  assert.match(thread, /if \(!inSideChat\) noteTypedSend\(\);/);
  const provider = readSrc("features/chat/runtime-provider.tsx");
  assert.match(provider, /new StudioDictationAdapter\(\{ voiceLoop: !detached \}\)/);
});
