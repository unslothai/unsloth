// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

type OverlayModule = {
  NativeModelDropOverlay: (props: {
    state: { status: string; action?: string };
  }) => unknown;
};

test("native model drop overlay calls useT on every render, attach included", () => {
  let calls = 0;
  const { NativeModelDropOverlay } = loadWithStubs<OverlayModule>(
    new URL(
      "../src/features/native-intents/components/native-model-drop-overlay.tsx",
      import.meta.url,
    ),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      "@hugeicons/react": { HugeiconsIcon: () => null },
      "@hugeicons/core-free-icons": {},
      "@/i18n": {
        useT: () => {
          calls += 1;
          return (key: string) => key;
        },
      },
      "@/lib/utils": {
        cn: (...parts: unknown[]) => parts.filter(Boolean).join(" "),
      },
    },
  );
  for (const state of [
    { status: "idle" },
    { status: "attach" },
    { status: "valid", action: "load" },
    { status: "attach" },
    { status: "invalid" },
  ]) {
    calls = 0;
    NativeModelDropOverlay({ state });
    assert.equal(calls, 1, `useT calls for ${state.status}`);
  }
});

test("css never selects on translated aria-label, title or placeholder text", () => {
  const css = readSrc("index.css");
  assert.doesNotMatch(css, /\[(?:aria-label|title|placeholder|alt)[*^$~|]?=/);
});

test("pinned run settings footer sizes its picker and rename buttons by data attribute", () => {
  const row = readSrc(
    "features/model-picker/components/saved-run-settings-row.tsx",
  );
  assert.match(
    row,
    /aria-label=\{t\("modelConfigPage\.savedSettings\.pickerLabel"\)\}\s+data-run-settings-picker=""/,
  );
  assert.match(
    row,
    /aria-label=\{t\("modelConfigPage\.savedSettings\.renameThis"\)\}\s+data-run-settings-rename=""/,
  );
  const css = readSrc("index.css");
  assert.match(
    css,
    /\[data-pinned-footer\] :is\(\s*\[data-run-settings-picker\],\s*\[data-run-settings-rename\],/,
  );
  assert.match(
    css,
    /\[data-pinned-footer\] \[data-run-settings-rename\] \{\s*width: calc\(32px/,
  );
});
