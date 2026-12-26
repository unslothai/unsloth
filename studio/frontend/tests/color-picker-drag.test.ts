// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs, type StubElement } from "./helpers/module-stubs.ts";

type Props = Record<string, (event: object) => void>;

(globalThis as { window?: unknown }).window ??= globalThis;

function mountPicker() {
  const slots: unknown[] = [];
  const cleanups: (() => void)[] = [];
  let cursor = 0;
  const element = (type: unknown, props: Record<string, unknown>) => ({ type, props });
  const pass = (props: { children: unknown }) => props.children;
  const { ColorPickerSwatch } = loadWithStubs<{
    ColorPickerSwatch: (props: object) => StubElement;
  }>(new URL("../src/features/settings/components/color-picker.tsx", import.meta.url), {
    react: {
      useState: (initial: unknown) => {
        const at = cursor++;
        if (!(at in slots)) slots[at] = typeof initial === "function" ? initial() : initial;
        return [slots[at], (next: unknown) => (slots[at] = next)];
      },
      useRef: (initial: unknown) => {
        const at = cursor++;
        slots[at] ??= { current: initial };
        return slots[at];
      },
      useEffect: () => {},
      useLayoutEffect: (effect: () => () => void) => {
        const at = cursor++;
        if (slots[at]) return;
        slots[at] = true;
        cleanups.push(effect());
      },
    },
    "react/jsx-runtime": { jsx: element, jsxs: element, Fragment: pass },
    "@/components/ui/popover": { Popover: pass, PopoverContent: pass, PopoverTrigger: pass },
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/utils": { cn: (...names: unknown[]) => names.filter(Boolean).join(" ") },
    "@hugeicons/core-free-icons": {},
    "@hugeicons/react": {},
  });
  const colors: string[] = [];
  const find = (match: (node: StubElement) => boolean) => {
    cursor = 0;
    const walk = (node: unknown): StubElement | undefined => {
      if (Array.isArray(node)) return node.map(walk).find(Boolean);
      if (!node || typeof node !== "object" || !("props" in node)) return undefined;
      const el = node as StubElement;
      return match(el) ? el : walk(el.props.children);
    };
    const found = walk(ColorPickerSwatch({ value: "#ff0000", label: "Accent", onChange: (hex: string) => colors.push(hex) }));
    assert.ok(found);
    return found.props;
  };
  const area = () => {
    const props = find((node) => node.props.role === "slider");
    (props.ref as { current: unknown }).current = {
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }),
    };
    return props as Props;
  };
  const at = (clientX: number, clientY: number) => ({ clientX, clientY, buttons: 1, pointerId: 1, currentTarget: { setPointerCapture() {} } });
  return {
    colors,
    at,
    area,
    shown: () => find((node) => node.props.role === "slider")["aria-valuetext"],
    release: () => (find((node) => node.props.className === "flex flex-col gap-3") as Props).onPointerUp({}),
    hue: () => find((node) => node.props.type === "range") as Props,
    unmount: () => cleanups.forEach((cleanup) => cleanup()),
  };
}

test("a colour drag moves its thumb at once and the page when it pauses or ends", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { colors, area, at, shown, release } = mountPicker();
  area().onPointerDown(at(100, 0));
  for (const y of [20, 40, 50]) {
    area().onPointerMove(at(100, y));
    t.mock.timers.tick(50);
  }
  assert.equal(shown(), "#800000");
  assert.deepEqual(colors, [], "every move restyled the whole page");
  t.mock.timers.tick(50);
  assert.deepEqual(colors, ["#800000"]);
  area().onPointerMove(at(100, 0));
  release();
  assert.deepEqual(colors, ["#800000", "#ff0000"]);
  t.mock.timers.tick(1000);
  assert.equal(colors.length, 2);
});

test("hue, keys and closing the page keep the last colour", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const held = mountPicker();
  held.hue().onChange({ target: { value: "240" } });
  assert.deepEqual(held.colors, []);
  held.release();
  assert.deepEqual(held.colors, ["#0000ff"]);
  held.area().onKeyDown({ key: "ArrowDown", shiftKey: true, preventDefault() {} });
  assert.deepEqual(held.colors, ["#0000ff", "#0000e6"]);
  held.area().onPointerMove(held.at(100, 50));
  held.unmount();
  assert.deepEqual(held.colors, ["#0000ff", "#0000e6", "#000080"]);
});
