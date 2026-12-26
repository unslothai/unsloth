// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// formatValue only formats the shown number; displayValue is a placeholder, so committing it is an edit.

import assert from "node:assert/strict";
import test from "node:test";

import * as typedNumber from "../src/lib/typed-number.ts";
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
    "@/lib/typed-number": typedNumber,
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

const temperature = { value: 1.3, min: 0, max: 2, step: 0.01 };
const context = { value: 4096, min: 128, max: 2_000_000, step: 128 };
const penalty = { value: 1.3, min: -2, max: 2, step: 0.01 };
const budget = { value: 1.5, min: 0, max: 9_999_999, step: 0.5 };

function typeInto(props: Props, text: string, lang = "en") {
  const calls: number[] = [];
  const view = mount({ ...props, onChange: (v: number) => calls.push(v) });
  let input = view.render();
  (input.onFocus as (e: unknown) => void)({ currentTarget: {} });
  input = view.render();
  for (let end = 1; end <= text.length; end++) {
    (input.onChange as (e: unknown) => void)({ target: { value: `${end > 1 ? input.value : ""}${text[end - 1]}` } });
    input = view.render();
  }
  if (text === "") (input.onChange as (e: unknown) => void)({ target: { value: "" } });
  assert.deepEqual(calls, [], "committed while typing");
  const shown = view.render().value;
  const scope = globalThis as { document?: unknown };
  scope.document = { documentElement: { lang } };
  try {
    (view.render().onBlur as () => void)();
  } finally {
    delete scope.document;
  }
  return { shown, committed: calls[0] ?? null };
}

const LANGUAGES = ["en", "de", "fr", "pt-BR"];

test("the separators stay in the box while typing", () => {
  for (const text of ["0,7", "16.384", "1.048.576", "1.234,5"]) {
    assert.equal(typeInto(budget, text).shown, text);
  }
});

test("a decimal box reads a decimal comma and a decimal dot in every language", () => {
  for (const lang of LANGUAGES) {
    for (const [text, want] of [["0,7", 0.7], ["0.7", 0.7], [",7", 0.7], [".7", 0.7], ["0,95", 0.95], ["1.000", 1], ["0,", 0], ["0.", 0], ["1,", 1]] as const) {
      assert.equal(typeInto(temperature, text, lang).committed, want, `${lang} ${text}`);
    }
    assert.equal(typeInto(penalty, "-0,5", lang).committed, -0.5);
    assert.equal(typeInto(budget, "1.234,5", lang).committed, 1234.5);
    assert.equal(typeInto(budget, "1,234.5", lang).committed, 1234.5);
    assert.equal(typeInto(budget, "1.048.576", lang).committed, 1048576);
    assert.equal(typeInto(budget, "1,048,576", lang).committed, 1048576);
    assert.equal(typeInto(budget, "1,31,072", lang).committed, 131072);
    for (const text of ["", ",", "."]) assert.equal(typeInto(temperature, text, lang).committed, null);
  }
});

test("1,000 in a decimal box follows the language", () => {
  assert.equal(typeInto(budget, "1,000", "en").committed, 1000);
  assert.equal(typeInto(budget, "1,000", "de").committed, 1);
  assert.equal(typeInto(budget, "1,000", "pt-BR").committed, 1);
});

test("a whole-number box reads either separator as grouping in every language", () => {
  for (const lang of LANGUAGES) {
    for (const text of ["16384", "16,384", "16.384", "16 384", "16\u00a0384", "16\u202f384", "16.384,"]) {
      assert.equal(typeInto(context, text, lang).committed, 16384, `${lang} ${text}`);
    }
    for (const text of ["1.048.576", "1,048,576"]) {
      assert.equal(typeInto(context, text, lang).committed, 1048576, `${lang} ${text}`);
    }
    for (const text of ["1,000", "1.000"]) {
      assert.equal(typeInto({ ...context, step: 1 }, text, lang).committed, 1000, `${lang} ${text}`);
    }
  }
});
