// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */
import assert from "node:assert/strict";
import { test } from "node:test";

import { jsxRuntime, open, type Props, react } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const src = (path: string) => new URL(`../src/${path}`, import.meta.url);
const names: Props = new Proxy({}, { get: (_target, name) => name });

function RadixRoot({ asChild, children, onValueChange, onValueCommit, ...props }: Props) {
  const handlers = {
    onPointerDown: (event: Props) => event.target.thumb || onValueChange([event.clientX]),
    onPointerMove: (event: Props) => onValueChange([event.clientX]),
    onPointerUp: (event: Props) => onValueCommit([event.clientX]),
  };
  return asChild
    ? { ...children, props: { ...props, ...handlers, ...children.props } }
    : { type: "span", props: { ...props, ...handlers, children } };
}

let scrolled: (event: Props) => void = () => {};
Object.assign(globalThis, {
  window: new EventTarget(),
  document: { addEventListener: (type: string, listener: typeof scrolled) => type === "scroll" && (scrolled = listener) },
  requestAnimationFrame: () => 0,
});

let redraw: () => void = () => {};
const shared: Props = {
  react,
  "react/jsx-runtime": jsxRuntime,
  "react-dom": { flushSync: (run: () => void) => (run(), redraw()) },
  "@/lib/utils": { cn: (...parts: unknown[]) => parts.filter(Boolean).join(" ") },
  "@/components/ui/tooltip": names,
  "@/components/ui/popover": names,
  "@/i18n": { useT: () => (key: string) => key },
  "@hugeicons/core-free-icons": names,
  "@hugeicons/react": names,
  "radix-ui": { Slider: { ...names, Root: RadixRoot, Track: "Track", Range: "Range", Thumb: "Thumb" } },
  get "@/hooks/use-touch-slide"() {
    return loadWithStubs(src("hooks/use-touch-slide.ts"), shared);
  },
  get "@/hooks/use-paced-commit"() {
    return loadWithStubs(src("hooks/use-paced-commit.ts"), shared);
  },
};

async function mountSlider() {
  const said: string[] = [];
  const { Slider } = loadWithStubs<any>(src("components/ui/slider.tsx"), shared);
  const view = open(Slider, () => ({
    value: [50],
    onValueChange: ([next]: number[]) => said.push(`change ${next}`),
    onValueCommit: ([next]: number[]) => said.push(`commit ${next}`),
  }));
  await view.settle();
  redraw = () => void view.settle();
  return { said, root: () => view.find("span")[0].props, settle: view.settle };
}

async function mountEffort() {
  const said: string[] = [];
  const { EffortSlider } = loadWithStubs<any>(
    src("components/assistant-ui/composer-model-picker/effort-slider.tsx"),
    shared,
  );
  const view = open(EffortSlider, () => ({
    title: "Effort",
    levels: ["low", "medium", "high"].map((value) => ({ value, label: value })),
    value: "medium",
    onChange: (next: string) => said.push(next),
  }));
  await view.settle();
  redraw = () => void view.settle();
  return { said, root: () => view.find("div", { role: "slider" })[0].props, settle: view.settle };
}

async function mountHue() {
  const said: string[] = [];
  const { ColorPickerSwatch } = loadWithStubs<any>(src("features/settings/components/color-picker.tsx"), shared);
  const view = open(ColorPickerSwatch, () => ({ value: "#17b88b", label: "Accent", onChange: (hex: string) => said.push(hex) }));
  await view.settle();
  redraw = () => void view.settle();
  return { said, root: () => view.find("input", { type: "range" })[0].props, settle: view.settle };
}

type Mounted = Awaited<ReturnType<typeof mountSlider>>;
const page = { parentNode: null };
let clock = 1000;
let prevented = 0;
async function send({ root, settle }: Mounted, name: string, x: number, y: number, pointerType = "touch", pointerId = 1, thumb = false) {
  const surface = { setPointerCapture: () => {}, hasPointerCapture: () => true, parentNode: page, thumb };
  root()[`onPointer${name}`]?.({
    pointerType, pointerId, clientX: x, clientY: y, button: 0, timeStamp: (clock += 20),
    target: surface, currentTarget: surface, nativeEvent: { preventDefault: () => (prevented += 1) },
  });
  await settle();
}

for (const [name, mount] of [["the shared slider", mountSlider], ["the effort slider", mountEffort]] as const) {
  test(`a finger that scrolls the page from ${name} changes nothing`, async () => {
    const taken = await mount();
    await send(taken, "Down", 90, 300);
    await send(taken, "Move", 92, 288);
    await send(taken, "Cancel", 92, 288);
    assert.deepEqual(taken.said, [], "the browser took the touch for scrolling");

    const atTheEnd = await mount();
    await send(atTheEnd, "Down", 90, 300);
    await send(atTheEnd, "Move", 92, 280);
    await send(atTheEnd, "Move", 130, 200);
    await send(atTheEnd, "Up", 130, 200);
    assert.deepEqual(atTheEnd.said, [], "nothing was left to scroll, so no cancel came");

    const diagonal = await mount();
    await send(diagonal, "Down", 90, 300);
    await send(diagonal, "Move", 130, 260);
    await send(diagonal, "Cancel", 130, 260);
    assert.deepEqual(diagonal.said, [], "at 45 degrees the browser scrolls");
  });
}

test("a touch that stops a flick changes nothing, one that comes later is a tap", async () => {
  const slider = await mountSlider();
  scrolled({ target: page, timeStamp: clock });
  await send(slider, "Down", 90, 300);
  await send(slider, "Up", 90, 300);
  assert.deepEqual(slider.said, []);
  scrolled({ target: { parentNode: null }, timeStamp: clock + 200 });
  clock += 200;
  await send(slider, "Down", 90, 300);
  await send(slider, "Up", 90, 300);
  assert.deepEqual(slider.said, ["change 90", "commit 90"], "another part of the page was scrolling");
});

test("a slider waits until the browser has picked a direction", async () => {
  const slider = await mountSlider();
  await send(slider, "Down", 90, 300);
  await send(slider, "Move", 105, 300);
  assert.deepEqual(slider.said, [], "desktop Chrome can still scroll after 15 px sideways");
  await send(slider, "Move", 106, 300);
  assert.equal(slider.said.at(-1), "change 106");
});

test("a tap and a drag along the slider set it", async () => {
  const tap = await mountSlider();
  await send(tap, "Down", 90, 300);
  await send(tap, "Up", 90, 300);
  assert.deepEqual(tap.said, ["change 90", "commit 90"]);

  const drag = await mountSlider();
  await send(drag, "Down", 50, 300);
  await send(drag, "Move", 70, 305);
  await send(drag, "Move", 80, 340);
  await send(drag, "Up", 80, 340);
  assert.deepEqual(drag.said, ["change 50", "change 70", "change 80", "commit 80"]);

  const effort = await mountEffort();
  await send(effort, "Down", 0, 300);
  await send(effort, "Up", 0, 300);
  assert.deepEqual(effort.said, ["low"]);
});

test("a drag of a few pixels moves the thumb to where the finger lifts", async () => {
  const slider = await mountSlider();
  await send(slider, "Down", 50, 300, "touch", 1, true);
  await send(slider, "Move", 53, 300);
  await send(slider, "Up", 56, 301);
  assert.deepEqual(slider.said, ["change 56", "commit 56"]);
});

test("a tap brings no mouse events of its own", async () => {
  const slider = await mountSlider();
  prevented = 0;
  await send(slider, "Down", 90, 300);
  assert.equal(prevented, 1, "they would take the focus from the thumb");
});

test("a drag the browser cuts short saves the value it reached", async () => {
  const drag = await mountSlider();
  await send(drag, "Down", 50, 300);
  await send(drag, "Move", 70, 305);
  await send(drag, "Cancel", 70, 330);
  assert.deepEqual(drag.said, ["change 50", "change 70", "commit 70"]);
});

test("a native range waits for the same decision", async () => {
  const report = (hue: Mounted, value: number) => hue.root().onChange({ target: { value: String(value) }, currentTarget: { value: String(value) } });
  const swiped = await mountHue();
  await send(swiped, "Down", 90, 300);
  report(swiped, 220);
  await send(swiped, "Move", 92, 270);
  await send(swiped, "Cancel", 92, 270);
  report(swiped, 222);
  swiped.root().onTouchEnd?.();
  assert.deepEqual(swiped.said, []);

  report(swiped, 0);
  assert.deepEqual(swiped.said, ["#b81717"], "the keyboard still works after a swipe");

  const tapped = await mountHue();
  await send(tapped, "Down", 90, 300);
  report(tapped, 219);
  report(tapped, 0);
  assert.deepEqual(tapped.said, []);
  await send(tapped, "Up", 93, 300);
  assert.deepEqual(tapped.said, ["#b81717"]);
});

test("a native range keeps its value when the finger comes back to it", async () => {
  const slideTo = async (hue: Mounted, x: number, value?: number) => {
    await send(hue, "Move", x, 300);
    hue.root().onTouchMove?.();
    if (value !== undefined) hue.root().onChange({ currentTarget: { value: String(value) } });
  };
  const returned = await mountHue();
  await send(returned, "Down", 90, 300);
  await slideTo(returned, 99, 120);
  await slideTo(returned, 90);
  await send(returned, "Up", 90, 300);
  assert.deepEqual(returned.said, []);

  const away = await mountHue();
  await send(away, "Down", 90, 300);
  await slideTo(away, 95, 120);
  await slideTo(away, 99, 0);
  await send(away, "Up", 99, 300);
  assert.deepEqual(away.said, ["#b81717"]);
});

test("a second finger that scrolls does not disturb the one that drags", async () => {
  const slider = await mountSlider();
  await send(slider, "Down", 50, 300);
  await send(slider, "Move", 70, 300);
  await send(slider, "Down", 10, 300, "touch", 2);
  await send(slider, "Move", 10, 250, "touch", 2);
  await send(slider, "Up", 10, 200, "touch", 2);
  await send(slider, "Up", 70, 300);
  assert.deepEqual(slider.said, ["change 50", "change 70", "commit 70"]);
});

test("a mouse and a pen set the value as they press", async () => {
  for (const pointer of ["mouse", "pen"]) {
    const slider = await mountSlider();
    await send(slider, "Down", 90, 300, pointer);
    assert.deepEqual(slider.said, ["change 90"], pointer);
  }
});

test("the page can scroll from every slider", () => {
  for (const file of [
    "components/ui/slider.tsx",
    "components/assistant-ui/composer-model-picker/effort-slider.tsx",
    "features/hub/catalog/model-search-filters.tsx",
  ]) {
    const source = readSrc(file);
    assert.doesNotMatch(source, /touch-none/, file);
    assert.match(source, /touch-pan-y|<SliderRoot/, file);
  }
  for (const file of [
    "components/assistant-ui/audio-player.tsx",
    "features/browser/video-file.tsx",
    "features/settings/components/color-picker.tsx",
  ]) {
    const source = readSrc(file);
    assert.equal(source.match(/useTouchRange\(/g)?.length, source.match(/type="range"/g)?.length, file);
  }
});
