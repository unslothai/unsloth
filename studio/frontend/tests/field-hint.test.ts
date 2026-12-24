// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  loadWithStubs,
  type StubElement,
  stubJsxRuntime,
} from "./helpers/module-stubs.ts";

const DOCS = "https://unsloth.ai/docs/example";

const Passthrough = ({ children }: { children?: unknown }) => children;
const Tooltip = ({ children }: { children?: unknown }) => children;

const stubs = {
  "react/jsx-runtime": stubJsxRuntime(),
  "@/components/ui/tooltip": {
    Tooltip,
    TooltipContent: Passthrough,
    TooltipTrigger: Passthrough,
  },
  "@/components/ui/slider": { Slider: () => null },
  "@/components/ui/badge": { Badge: () => null },
  "@/components/resource-picker/picker-focus": {
    PICKER_FOCUS_VISIBLE_CLASS: "",
  },
  "@/hooks/use-number-draft": { useNumberDraft: () => ({}) },
  "@/i18n": { useT: () => (key: string) => key },
  "@/lib/utils": { cn: () => "" },
  "@hugeicons/core-free-icons": {},
  "@hugeicons/react": { HugeiconsIcon: () => null },
};

const fieldHint = loadWithStubs<
  typeof import("../src/components/field-hint.tsx")
>(new URL("../src/components/field-hint.tsx", import.meta.url), stubs);

const { ParamsSliderRow } = loadWithStubs<
  typeof import("../src/features/studio/sections/params-section-controls.tsx")
>(
  new URL(
    "../src/features/studio/sections/params-section-controls.tsx",
    import.meta.url,
  ),
  { ...stubs, "@/components/field-hint": fieldHint },
);

const { MethodPicker } = loadWithStubs<
  typeof import("../src/features/export/components/method-picker.tsx")
>(
  new URL(
    "../src/features/export/components/method-picker.tsx",
    import.meta.url,
  ),
  {
    ...stubs,
    "@/components/field-hint": fieldHint,
    "../constants": {
      EXPORT_METHODS: [
        { value: "merged", title: "Merged", description: "", tooltip: "Tip" },
      ],
    },
  },
);

/** Every element from the root down to the first match, with function components rendered. */
function pathTo(
  node: unknown,
  match: (element: StubElement) => boolean,
  path: StubElement[] = [],
): StubElement[] | null {
  if (Array.isArray(node)) {
    for (const child of node) {
      const found = pathTo(child, match, path);
      if (found) return found;
    }
    return null;
  }
  if (!node || typeof node !== "object") return null;
  const element = node as StubElement;
  const here = [...path, element];
  if (match(element)) return here;
  const rendered =
    typeof element.type === "function"
      ? (element.type as (props: unknown) => unknown)(element.props)
      : element.props.children;
  return pathTo(rendered, match, here);
}

const isLink = (element: StubElement) => element.type === "a";
const isTooltip = (element: StubElement) => element.type === Tooltip;

function click(path: StubElement[]): void {
  let stopped = false;
  const event = {
    stopPropagation: () => {
      stopped = true;
    },
  };
  for (const { type, props } of [...path].reverse()) {
    if (typeof type !== "string") continue;
    (props.onClick as ((e: typeof event) => void) | undefined)?.(event);
    if (stopped) return;
  }
}

function sliderRow(docsHref?: string): StubElement {
  return {
    type: ParamsSliderRow,
    props: { label: "Rank", tooltip: "Tip", docsHref, value: 1 },
  };
}

test("a training setting's docs link sits in a tooltip the pointer can move onto", () => {
  const path = pathTo(sliderRow(DOCS), isLink);
  assert.ok(path, "the tooltip holds the link");
  assert.equal(path.at(-1)?.props.href, DOCS);
  assert.equal(
    path.find(isTooltip)?.props.disableHoverableContent,
    false,
  );
});

test("a hint without a link keeps the provider's immediate switch", () => {
  assert.equal(pathTo(sliderRow(), isLink), null);
  const tooltip = pathTo(sliderRow(), isTooltip)?.at(-1);
  assert.ok(tooltip);
  assert.equal(tooltip.props.disableHoverableContent, undefined);
});

test("a training setting's info button is named after the setting", () => {
  const button = pathTo(sliderRow(), ({ type }) => type === "button")?.at(-1);
  assert.equal(button?.props["aria-label"], "Rank");
});

test("opening an export method's docs does not pick that method", () => {
  const picked: string[] = [];
  const picker: StubElement = {
    type: MethodPicker,
    props: { value: "gguf", onChange: (method: string) => picked.push(method) },
  };
  const link = pathTo(picker, isLink);
  assert.ok(link);
  click(link);
  assert.deepEqual(picked, []);

  const card = pathTo(picker, ({ type }) => type === "button");
  assert.ok(card);
  click(card);
  assert.deepEqual(picked, ["merged"]);
});
