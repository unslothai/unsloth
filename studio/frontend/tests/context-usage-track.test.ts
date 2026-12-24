// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import * as jsxRuntime from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const pass = ({ children }: React.PropsWithChildren) => children;
const { ContextUsageBar } = loadWithStubs<
  typeof import("../src/features/chat/components/context-usage-bar.tsx")
>(
  new URL("../src/features/chat/components/context-usage-bar.tsx", import.meta.url),
  {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@/components/ui/tooltip": { Tooltip: pass, TooltipContent: pass, TooltipTrigger: () => null },
    "@/components/ui/popover": { Popover: pass, PopoverContent: pass, PopoverTrigger: pass },
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/utils": { cn: (...args: unknown[]) => args.filter(Boolean).join(" ") },
  },
  { relativePassthrough: true },
);

function render(props: React.ComponentProps<typeof ContextUsageBar> = {}) {
  return renderToStaticMarkup(React.createElement(ContextUsageBar, {
    used: 250,
    total: 1000,
    renderPanel: (renderUsage) => renderUsage(),
    ...props,
  }));
}

const track = /data-slot="context-usage-track"/;

test("the local panel shows the current aggregate while a split is unavailable", () => {
  for (const used of [250, 500, 1200]) {
    const html = render({ used, compactAt: 750 });
    assert.match(html, track);
    assert.ok(html.includes(`flex-basis:${Math.min(used / 10, 100)}%`));
    assert.ok(html.includes("inset-inline-start:75%"));
    assert.doesNotMatch(html, /context\.(systemPrompt|messages|tools)/);
  }
});

test("the aggregate track needs usage and a window and never duplicates a breakdown", () => {
  assert.doesNotMatch(render({ used: null }), track);
  assert.doesNotMatch(render({ total: null }), track);
  assert.doesNotMatch(render({ cloud: true }), track);
  assert.doesNotMatch(render({ renderPanel: undefined }), track);
  assert.doesNotMatch(render({ renderPanel: (renderUsage) => renderUsage(false) }), track);
});
