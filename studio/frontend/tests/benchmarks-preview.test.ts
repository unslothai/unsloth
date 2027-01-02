// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("Chat preview reacts to setting and clearing a fixed sampling seed", async () => {
  const state = { params: { seed: null as number | null } };
  let notify = (_s: typeof state) => {};
  const oldWindow = globalThis.window;
  globalThis.window = {
    clearTimeout() {},
    setTimeout(cb: () => void) { cb(); return 1; },
  } as unknown as Window & typeof globalThis;
  const { SettingsRows } = loadWithStubs<typeof import("../src/features/benchmarks/components/run-preview.tsx")>(
    new URL("../src/features/benchmarks/components/run-preview.tsx", import.meta.url),
    {
      react,
      "react/jsx-runtime": jsxRuntime,
      "@/components/ui/button": {},
      "@/components/ui/popover": {},
      "@/lib/utils": { cn: () => "" },
      "@hugeicons/core-free-icons": {},
      "@hugeicons/react": {},
      "./bench-ui": {},
      "./bench-parts": { MetaRow: "MetaRow" },
      "@/features/chat": {
        useChatRuntimeStore: {
          getState: () => state,
          subscribe(fn: typeof notify) { notify = fn; return () => {}; },
        },
      },
      "../api/chat-base": { useChatSettings: () => [] },
      "../api/chat-session": {
        snapshotChatTurn: async () => ({ features: { tools: [], seed: state.params.seed } }),
      },
      "../lib/bench-math": math,
      "../stores/benchmarks-store": {
        useBenchmarksStore: (select: (s: unknown) => unknown) => select({
          config: { variants: [], promptSet: math.SESSION_PROMPT_ID }, disabled: [],
        }),
      },
    },
  );
  const view = open(() => SettingsRows({}));
  try {
    await view.settle();
    for (const seed of [null, 0, 42, null]) {
      state.params.seed = seed;
      notify(state);
      await view.settle();
      const title = view.find("MetaRow", { label: "Chat" })[0].props.title;
      if (seed == null) assert.doesNotMatch(title, /fixed seed/);
      else assert.ok(title.includes(`seed ${seed}, prompt cache off`), title);
    }
  } finally {
    view.close();
    globalThis.window = oldWindow;
  }
});

test("the custom prompt editor and runner agree on longer separator lines", async () => {
  const customPrompt = "first\r\n  ---- \r\nsecond\n";
  const { SetupPanel } = loadWithStubs<typeof import("../src/features/benchmarks/components/setup-panel.tsx")>(
    new URL("../src/features/benchmarks/components/setup-panel.tsx", import.meta.url),
    {
      react,
      "react/jsx-runtime": jsxRuntime,
      "@/components/segmented-tabs": {},
      "@/components/ui/select": {},
      "@/components/ui/tabs": { Tabs: "Tabs" },
      "@/components/ui/textarea": { Textarea: "Textarea" },
      "@/features/chat": {},
      "@/lib/chevron-icons": {},
      "@/lib/tick-icon": {},
      "@/lib/utils": { cn: () => "" },
      "@hugeicons/core-free-icons": {},
      "@hugeicons/react": {},
      "./bench-model-picker": {},
      "./bench-parts": { SetupCard: "SetupCard", Field: "Field" },
      "./family-colors": { useFamilyColors: () => ({}) },
      "../lib/bench-math": math,
      "../stores/benchmarks-store": {
        useBenchmarksStore: (select: (s: unknown) => unknown) => select({
          config: { variants: [], sweep: "spec", promptSet: math.CUSTOM_PROMPT_ID, customPrompt }, disabled: [],
        }),
      },
    },
  );
  const view = open(() => SetupPanel({ maxContext: null, shape: null, summary: null, footer: null }));
  try {
    await view.settle();
    const editor = view.find("Textarea").map((node) => node.props.value as string);
    assert.deepEqual(editor, ["first", "second\n"]);
    assert.deepEqual(editor.map((p) => p.trim()), math.promptsFor(math.CUSTOM_PROMPT_ID, customPrompt));
  } finally {
    view.close();
  }
});
