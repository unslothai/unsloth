// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs, type StubElement } from "./helpers/module-stubs.ts";
import { page, stubFrames } from "./helpers/paced-frames.ts";

type Props = Record<string, (event: object) => void>;

function mountPicker() {
  const slots: unknown[] = [];
  const cleanups: ((() => void) | void)[] = [];
  let cursor = 0;
  const element = (type: unknown, props: Record<string, unknown>) => ({ type, props });
  const pass = (props: { children: unknown }) => props.children;
  const react = {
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
    useLayoutEffect: (effect: () => (() => void) | void, deps: unknown[]) => {
      const at = cursor++;
      const previous = slots[at] as unknown[] | undefined;
      if (previous && deps.every((dep, index) => Object.is(dep, previous[index]))) return;
      slots[at] = deps;
      cleanups.push(effect());
    },
  };
  const { ColorPickerSwatch } = loadWithStubs<{
    ColorPickerSwatch: (props: object) => StubElement;
  }>(new URL("../src/features/settings/components/color-picker.tsx", import.meta.url), {
    react,
    "react/jsx-runtime": { jsx: element, jsxs: element, Fragment: pass },
    "@/components/ui/popover": { Popover: pass, PopoverContent: pass, PopoverTrigger: pass },
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/utils": { cn: (...names: unknown[]) => names.filter(Boolean).join(" ") },
    "@hugeicons/core-free-icons": {},
    "@hugeicons/react": {},
    "@/hooks/use-paced-commit": loadWithStubs(new URL("../src/hooks/use-paced-commit.ts", import.meta.url), { react }),
    "@/hooks/use-touch-slide": loadWithStubs(new URL("../src/hooks/use-touch-slide.ts", import.meta.url), {
      react,
      "react-dom": { flushSync: (run: () => void) => run() },
    }),
  });
  const colors: string[] = [];
  let value = "#ff0000";
  const find = (match: (node: StubElement) => boolean) => {
    cursor = 0;
    const walk = (node: unknown): StubElement | undefined => {
      if (Array.isArray(node)) return node.map(walk).find(Boolean);
      if (!node || typeof node !== "object" || !("props" in node)) return undefined;
      const el = node as StubElement;
      return match(el) ? el : walk(el.props.children);
    };
    const found = walk(ColorPickerSwatch({ value, label: "Accent", onChange: (hex: string) => colors.push(hex) }));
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
    setValue: (next: string) => (value = next),
    at,
    area,
    shown: () => find((node) => node.props.role === "slider")["aria-valuetext"],
    release: (type = "onPointerUp") => (find((node) => node.props.className === "flex flex-col gap-3") as Props)[type]({}),
    hue: () => find((node) => node.props.type === "range") as Props,
    unmount: () => cleanups.forEach((cleanup) => cleanup?.()),
  };
}

test("a colour drag moves its thumb at once and a slow page when it pauses or ends", (t) => {
  const { paint, wait } = stubFrames(t);
  const { colors, area, at, shown, release } = mountPicker();
  area().onPointerDown(at(100, 0));
  paint(500);
  area().onPointerMove(at(100, 10));
  paint(500);
  assert.deepEqual(colors, ["#ff0000", "#e60000"]);
  for (const y of [20, 40, 50]) {
    area().onPointerMove(at(100, y));
    wait(50);
  }
  assert.equal(shown(), "#800000");
  assert.equal(colors.length, 2, "every move restyled the whole page");
  wait(50);
  assert.deepEqual(colors.slice(2), ["#800000"]);
  area().onPointerMove(at(100, 0));
  release();
  assert.deepEqual(colors.slice(2), ["#800000", "#ff0000"]);
  wait(1000);
  assert.equal(colors.length, 4);
});

test("a colour drag on a cheap page is shown once per frame", (t) => {
  const { paint } = stubFrames(t);
  const { colors, area, at } = mountPicker();
  area().onPointerDown(at(100, 0));
  for (const y of [10, 20, 40, 50]) area().onPointerMove(at(100, y));
  assert.deepEqual(colors, ["#ff0000"]);
  paint(16);
  assert.deepEqual(colors, ["#ff0000", "#800000"]);
});

test("hue, keys and closing the page keep the last colour", (t) => {
  stubFrames(t);
  const held = mountPicker();
  held.hue().onChange({ currentTarget: { value: "120" } });
  held.hue().onChange({ currentTarget: { value: "240" } });
  assert.deepEqual(held.colors, ["#00ff00"]);
  held.release();
  assert.deepEqual(held.colors, ["#00ff00", "#0000ff"]);
  const down = () => held.area().onKeyDown({ key: "ArrowDown", shiftKey: true, preventDefault() {} });
  down();
  assert.deepEqual(held.colors.slice(2), ["#0000e6"]);
  down();
  held.release("onKeyUp");
  assert.deepEqual(held.colors.slice(2), ["#0000e6", "#0000cc"]);
  held.area().onPointerMove(held.at(100, 0));
  held.area().onPointerMove(held.at(100, 50));
  held.unmount();
  assert.deepEqual(held.colors.slice(4), ["#0000ff", "#000080"]);
});

test("leaving the page during a colour drag keeps the last colour", (t) => {
  stubFrames(t);
  const { colors, area, at } = mountPicker();
  area().onPointerDown(at(100, 0));
  area().onPointerMove(at(100, 50));
  assert.deepEqual(colors, ["#ff0000"]);
  page.dispatchEvent(new Event("pagehide"));
  assert.deepEqual(colors, ["#ff0000", "#800000"]);
});

test("a colour set elsewhere is not overwritten by a move that waits", (t) => {
  const { wait } = stubFrames(t);
  const { colors, area, at, setValue, release } = mountPicker();
  area().onPointerDown(at(100, 10));
  setValue("#e60000");
  area().onPointerMove(at(100, 50));
  setValue("#00ff00");
  area();
  wait(1000);
  release();
  assert.deepEqual(colors, ["#e60000"]);
  area().onPointerMove(at(100, 0));
  assert.deepEqual(colors, ["#e60000", "#ff0000"], "a move after the change is the newer intent");
});

test("a finger on the hue commits when it lifts, a scroll does not", (t) => {
  stubFrames(t);
  const picker = mountPicker();
  const touch = (type: string, clientX: number, clientY: number) => {
    picker.hue()[type]({ pointerType: "touch", pointerId: 1, clientX, clientY, timeStamp: 5000, target: { parentNode: null } });
    if (type === "onPointerUp") picker.release();
  };
  touch("onPointerDown", 0, 0);
  picker.hue().onChange({ currentTarget: { value: "120" } });
  touch("onPointerMove", 0, 40);
  touch("onPointerUp", 0, 40);
  picker.hue().onTouchEnd({});
  assert.deepEqual(picker.colors, []);
  touch("onPointerDown", 0, 0);
  picker.hue().onChange({ currentTarget: { value: "120" } });
  touch("onPointerUp", 0, 0);
  assert.deepEqual(picker.colors, ["#00ff00"]);
});
