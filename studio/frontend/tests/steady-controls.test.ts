// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import React from "react";

import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

type Props = Record<string, unknown> & { onPick?: (id: string) => string; onClose?: () => void };
type Drawn = { type: { $$typeof: symbol; type: unknown }; props: Props };

const none = () => null;
const isMemo = (component: unknown) =>
  (component as { $$typeof?: symbol }).$$typeof === Symbol.for("react.memo");

/** One mounted instance: every call of `render` is one more render of the same control. */
function mount(Control: unknown, callbacks: string[]) {
  const slots: unknown[] = [];
  let at = 0;
  const kept = <T>(make: () => T): T => (slots[at++] ??= make()) as T;
  let commit = none as () => void;
  const { steady } = loadWithStubs<{
    steady: (control: unknown, callbacks: string[]) => (props: Props) => Drawn;
  }>(new URL("../src/lib/steady.tsx", import.meta.url), {
    react: {
      memo: React.memo,
      useRef: (value: unknown) => kept(() => ({ current: value })),
      useState: (make: () => unknown) => [kept(make)],
      useInsertionEffect: (run: () => void) => {
        commit = run;
      },
    },
    "react/jsx-runtime": stubJsxRuntime(),
  });
  const Steady = steady(Control, callbacks);
  return (props: Props) => {
    at = 0;
    const drawn = Steady(props);
    commit();
    return drawn;
  };
}

test("a steady control keeps its callbacks, and they call the owner's newest ones", () => {
  const Control = () => null;
  const render = mount(Control, ["onPick", "onClose"]);
  const first = render({ value: 1, onPick: (id) => `first ${id}` });
  const second = render({ value: 1, onPick: (id) => `second ${id}` });
  assert.ok(isMemo(first.type));
  assert.equal(first.type.type, Control);
  assert.equal(first.props.onPick, second.props.onPick);
  assert.equal(first.props.onPick?.("a"), "second a");
  assert.deepEqual(Object.keys(second.props), ["value", "onPick"]);
});

test("a steady control passes on every other prop, and a callback that comes or goes", () => {
  const render = mount(none, ["onPick", "onClose"]);
  const label = { text: "Steps" };
  assert.equal(render({ value: 1, label }).props.label, label);
  assert.equal(render({ value: 2 }).props.value, 2);
  let closed = 0;
  const open = render({ value: 2, onClose: () => void (closed += 1) });
  open.props.onClose?.();
  assert.equal(closed, 1);
  assert.equal(render({ value: 2, onClose: undefined }).props.onClose, undefined);
});

test("a prop nobody named redraws the control, so a handler added later cannot go stale", () => {
  const render = mount(none, ["onPick"]);
  const older = () => {};
  const newer = () => {};
  assert.equal(render({ onClose: older }).props.onClose, older);
  assert.equal(render({ onClose: newer }).props.onClose, newer);
});
