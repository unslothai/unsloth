// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// formatValue only formats the shown number; displayValue is a placeholder, so committing it is an edit.

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

type Props = Record<string, unknown>;
type Handle = { commit: () => number | null };

function mount(props: Props) {
  const slots: unknown[] = [];
  const effects: Array<() => void> = [];
  let cursor = 0;
  let handle: Handle | null = null;
  const react = {
    forwardRef: (render: unknown) => render,
    useState: (init: unknown) => {
      const k = cursor++;
      if (!(k in slots)) slots[k] = init;
      return [slots[k], (v: unknown) => (slots[k] = v)];
    },
    useRef: (init: unknown) => {
      const k = cursor++;
      if (!(k in slots)) slots[k] = { current: init };
      return slots[k];
    },
    useEffect: (fn: () => void) => {
      cursor++;
      effects.push(fn);
    },
    useImperativeHandle: (_ref: unknown, make: () => Handle) => {
      cursor++;
      handle = make();
    },
  };
  const { NumericValueInput } = loadWithStubs<{
    NumericValueInput: (p: Props, ref: unknown) => { props: Props };
  }>(new URL("../src/features/model-picker/components/numeric-value-input.tsx", import.meta.url), {
    react,
    "react/jsx-runtime": stubJsxRuntime(),
    "@/lib/utils": { cn: (...c: unknown[]) => c.filter(Boolean).join(" ") },
  });
  const render = () => {
    cursor = 0;
    effects.length = 0;
    const input = NumericValueInput(props, null).props;
    for (const fn of effects) fn();
    return input;
  };
  return { render, handle: () => handle as unknown as Handle };
}

function retypeShown(props: Props) {
  const view = mount(props);
  let input = view.render();
  (input.onFocus as (e: unknown) => void)({ currentTarget: {} });
  input = view.render();
  for (const value of ["409", "4096"]) {
    (input.onChange as (e: unknown) => void)({ target: { value } });
    input = view.render();
  }
  return { view, input };
}

const base = { value: 4096, min: 128, max: 131072, step: 128 };
const format = (v: number) => v.toLocaleString("en-US");
globalThis.requestAnimationFrame = (() => 0) as typeof requestAnimationFrame;

test("formatValue formats the blurred number and yields to a displayValue placeholder", () => {
  assert.equal(mount({ ...base, onChange: () => {}, formatValue: format }).render().value, "4,096");
  assert.equal(
    mount({ ...base, onChange: () => {}, formatValue: format, displayValue: "—" }).render().value,
    "—",
  );
});

test("an edit back to the formatted number does not commit it", () => {
  const calls: number[] = [];
  const { view, input } = retypeShown({ ...base, onChange: (v: number) => calls.push(v), formatValue: format });
  (input.onBlur as () => void)();
  view.render();
  assert.deepEqual(calls, [], "an unchanged number was committed, which pins the context");
});

test("an edit back to the number under a placeholder still commits it", () => {
  const calls: number[] = [];
  const { view, input } = retypeShown({ ...base, onChange: (v: number) => calls.push(v), displayValue: "4,096" });
  (input.onBlur as () => void)();
  view.render();
  assert.deepEqual(calls, [4096]);
});

test("the imperative commit returns no pin for an unchanged number, and the edit for a changed one", () => {
  const calls: number[] = [];
  const same = retypeShown({ ...base, onChange: (v: number) => calls.push(v), formatValue: format });
  assert.equal(same.view.handle().commit(), null);
  assert.equal(calls.length, 0);

  const changed = mount({ ...base, onChange: (v: number) => calls.push(v), formatValue: format });
  let input = changed.render();
  (input.onFocus as (e: unknown) => void)({ currentTarget: {} });
  input = changed.render();
  (input.onChange as (e: unknown) => void)({ target: { value: "8192" } });
  changed.render();
  assert.equal(changed.handle().commit(), 8192);
  assert.deepEqual(calls, [8192]);
});
