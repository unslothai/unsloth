// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

type Props = Record<string, unknown>;
type Node = { type: unknown; props: Props };

function react() {
  const slots: unknown[] = [];
  let cursor = 0;
  return {
    rewind: () => (cursor = 0),
    useState: (init: unknown) => {
      const k = cursor++;
      if (!(k in slots)) slots[k] = init;
      return [slots[k], (next: unknown) => (slots[k] = next)];
    },
  };
}

function find(node: unknown, type: unknown): Node | null {
  if (Array.isArray(node)) return node.map((n) => find(n, type)).find(Boolean) ?? null;
  if (typeof node !== "object" || node === null) return null;
  const el = node as Node;
  return el.type === type ? el : find(el.props?.children, type);
}

const src = (path: string) => new URL(`../src/${path}`, import.meta.url);
const parts = new Proxy({}, { get: (_, name) => name });

function load(hooks: ReturnType<typeof react>) {
  const shared = { react: hooks, "react/jsx-runtime": stubJsxRuntime() };
  const draft = loadWithStubs<Props>(src("hooks/use-number-draft.ts"), shared);
  const controls = loadWithStubs<{ ParamsSliderRow: (p: Props) => Node }>(
    src("features/studio/sections/params-section-controls.tsx"),
    {
      ...shared,
      "@/components/ui/slider": parts,
      "@/components/ui/tooltip": parts,
      "@/hooks/use-number-draft": draft,
      "@hugeicons/core-free-icons": parts,
      "@hugeicons/react": parts,
    },
  );
  const { NumberInput } = loadWithStubs<{ NumberInput: (p: Props) => Node }>(
    src("components/ui/number-input.tsx"),
    { ...shared, "@/components/ui/input": { Input: "input" }, "@/hooks/use-number-draft": draft },
  );
  const dropoutRow = (state: Props) => {
    const { LoraParamsSection } = loadWithStubs<{ LoraParamsSection: () => Node }>(
      src("features/studio/sections/lora-params-section.tsx"),
      {
        ...shared,
        "@/components/ui/checkbox": parts,
        "@/components/ui/collapsible": parts,
        "@/components/ui/input": parts,
        "@/config/env": { usePlatformStore: () => "cuda" },
        "@/config/training": { getUiTargetModules: () => [], isCptTargetModuleActive: () => false },
        "@/features/training": {
          isTrainingLoraVariantSupportedOnDevice: () => true,
          useTrainingConfigStore: (select: (s: Props) => Props) =>
            select({ trainingMethod: "qlora", targetModules: [], ...state }),
        },
        "@/i18n": { useT: () => (key: string) => key },
        "@/lib/chevron-icons": parts,
        "@/types/training": { isAdapterMethod: () => true },
        "@hugeicons/react": parts,
        "zustand/react/shallow": { useShallow: (select: unknown) => select },
        "./params-section-controls": { ...controls, ParamsRow: "ParamsRow" },
        "./params-section-styles": { selectableOptionStateClassName: () => "" },
      },
    );
    const row = (node: unknown): Node | null => {
      if (Array.isArray(node)) return node.map(row).find(Boolean) ?? null;
      if (typeof node !== "object" || node === null) return null;
      const { props } = node as Node;
      return props?.label === "studio.params.dropout" ? (node as Node) : row(props?.children);
    };
    hooks.rewind();
    const { props } = row(LoraParamsSection()) as Node;
    return controls.ParamsSliderRow(props);
  };
  return { dropoutRow, NumberInput };
}

/** Types into a number input the way a browser and React do: a half-typed number reads as empty, and
 * a value prop that differs from it replaces the text. */
function type(render: () => Node, keys: string) {
  const reads = (text: string) =>
    /^-?(\d+|\d*\.\d+)(e[+-]?\d+)?$/i.test(text) ? text : /^\d+\.$/.test(text) ? text.slice(0, -1) : "";
  let text = "";
  const sync = () => {
    const { value } = render().props;
    const now = reads(text);
    // biome-ignore lint/suspicious/noDoubleEquals: React's own comparison for number inputs.
    if ((value === 0 && now === "") || now != value) text = String(value);
  };
  for (const key of keys) {
    text += key;
    (render().props.onChange as (e: unknown) => void)({ target: { value: reads(text) } });
    sync();
  }
  (render().props.onBlur as (() => void) | undefined)?.();
  sync();
  return text;
}

const TYPED = { "0.05": 0.05, "0.1": 0.1, ".05": 0.05, "1e-2": 0.01, "0.125": 0.125, "16": 16 };

for (const [keys, expected] of Object.entries(TYPED)) {
  test(`the LoRA dropout box keeps ${keys}`, () => {
    const { dropoutRow } = load(react());
    let value = 0;
    const box = type(
      () => find(dropoutRow({ loraDropout: value, setLoraDropout: (v: number) => (value = v) }), "input") as Node,
      keys,
    );
    assert.equal(value, expected);
    assert.equal(Number(box), expected);
  });

  test(`a training number box keeps ${keys}`, () => {
    const hooks = react();
    const { NumberInput } = load(hooks);
    let value: number | null = null;
    const box = type(() => {
      hooks.rewind();
      return NumberInput({
        value: value ?? "",
        onChange: (event: { target: { value: string } }) => {
          const next = Number(event.target.value);
          value = next > 0 ? next : null;
        },
      });
    }, keys);
    assert.equal(value, expected);
    assert.equal(Number(box), expected);
  });
}
