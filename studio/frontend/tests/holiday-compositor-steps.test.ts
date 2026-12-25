// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Without a GPU the holiday decorations are stepped by Chromium's compositor thread, on one 15 fps grid. Stepping them
// from the page, or redrawing a window-wide canvas for ten flakes, cost 3 to 4x an idle page (Composer gate, idle).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const g = globalThis as Record<string, unknown>;
const CHROME = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36";
const WEBKITGTK = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/2.46 Safari/605.1.15";

const steps = await import("../src/features/holiday/compositor-steps.ts");
const clock = await import("../src/features/holiday/frame-clock.ts");
const sprites = await import("../src/features/holiday/snow-sprites.ts");
const { holdHoliday } = await import("../src/features/holiday/hold.ts");
const { createEmbers } = await import("../src/features/holiday/fireside-embers.ts");
const { createSnow, flakeAt, makeFlakes } = await import("../src/features/holiday/snow-engine.ts");
const { resetSoftwareCompositing } = await import("../src/features/chat-background/software-compositing.ts");

type Timing = { duration: number; iterations: number; delay: number; direction?: string; easing?: string };

class FakeAnimation {
  playState = "running";
  startTime: number | null = null;
  currentTime = 0;
  sets = 0;
  onCancel: (() => void)[] = [];
  animationName: string | undefined;
  target: FakeElement;
  timing: Timing;
  keyframes: Record<string, unknown>[];
  pseudo: string | null;
  constructor(name: string | undefined, target: FakeElement, timing: Timing, keyframes: Record<string, unknown>[], pseudo: string | null = null) {
    this.animationName = name;
    this.target = target;
    this.timing = timing;
    this.keyframes = keyframes;
    this.pseudo = pseudo;
  }
  get effect() {
    return {
      target: this.target,
      pseudoElement: this.pseudo,
      getTiming: () => this.timing,
      getComputedTiming: () => this.timing,
      getKeyframes: () => this.keyframes,
    };
  }
  pause() {
    this.playState = "paused";
  }
  play() {
    this.playState = "running";
  }
  cancel() {
    this.playState = "idle";
    for (const fn of this.onCancel.splice(0)) fn();
  }
  addEventListener(type: string, fn: () => void) {
    if (type === "cancel") this.onCancel.push(fn);
  }
}

class FakeElement {
  children: FakeElement[] = [];
  parent: FakeElement | null = null;
  style: Record<string, string> = {};
  made: FakeAnimation[] = [];
  width = 0;
  height = 0;
  clientWidth = 1440;
  clientHeight = 900;
  tag: string;
  contexts = 0;
  constructor(tag: string) {
    this.tag = tag;
  }
  setAttribute() {}
  appendChild(el: FakeElement) {
    el.parent = this;
    this.children.push(el);
  }
  remove() {
    const { parent } = this;
    if (parent) parent.children = parent.children.filter((c) => c !== this);
  }
  getContext() {
    this.contexts++;
    return new Proxy({}, { get: () => () => undefined, set: () => true });
  }
  toDataURL() {
    return `data:${this.width}`;
  }
  animate(keyframes: Record<string, unknown>[], timing: Timing & { pseudoElement?: string }) {
    const a = new FakeAnimation(undefined, this, timing, keyframes, timing.pseudoElement ?? null);
    this.made.push(a);
    return a;
  }
  all(): FakeElement[] {
    return [this, ...this.children.flatMap((c) => c.all())];
  }
}

const { getContext } = FakeElement.prototype;

const listeners = new Map<string, Set<(e: unknown) => void>>();
const timers = new Map<number, () => void>();
let classChanged: () => void = () => undefined;
let resized: () => void = () => undefined;
let time = 1000;
let page: FakeAnimation[] = [];

function flush(): void {
  const due = [...timers.values()];
  timers.clear();
  for (const fn of due) fn();
}

function emit(type: string, event: unknown = {}): void {
  for (const fn of listeners.get(type) ?? []) fn(event);
}

const real: Record<string, PropertyDescriptor | undefined> = {};
function setup(ua: string, software: boolean): void {
  for (const k of ["navigator", "document", "window", "setTimeout", "clearTimeout", "MutationObserver", "ResizeObserver", "requestAnimationFrame", "cancelAnimationFrame", "performance"])
    real[k] ??= Object.getOwnPropertyDescriptor(globalThis, k);
  listeners.clear();
  timers.clear();
  page = [];
  const define = (k: string, value: unknown) => Object.defineProperty(globalThis, k, { configurable: true, writable: true, value });
  let id = 1;
  define("navigator", { userAgent: ua });
  define("performance", { now: () => time });
  define("setTimeout", (fn: () => void) => {
    timers.set(id, fn);
    return id++;
  });
  define("clearTimeout", (n: number) => timers.delete(n));
  define("requestAnimationFrame", () => id++);
  define("cancelAnimationFrame", () => undefined);
  define("MutationObserver", class {
    constructor(fn: () => void) {
      classChanged = fn;
    }
    observe() {}
    disconnect() {
      classChanged = () => undefined;
    }
  });
  define("ResizeObserver", class {
    constructor(fn: () => void) {
      resized = fn;
    }
    observe() {}
    disconnect() {
      resized = () => undefined;
    }
  });
  define("window", { devicePixelRatio: 1, innerWidth: 1440, innerHeight: 900 });
  define("document", {
    hidden: false,
    documentElement: { classList: { contains: () => false } },
    timeline: { get currentTime() { return time; } },
    getAnimations: () => page.filter((a) => a.playState !== "idle"),
    createElement: (tag: string) => new FakeElement(tag),
    addEventListener: (type: string, fn: (e: unknown) => void) => {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type)?.add(fn);
    },
    removeEventListener: (type: string, fn: (e: unknown) => void) => listeners.get(type)?.delete(fn),
  });
  g.__UNSLOTH_SOFTWARE_COMPOSITING__ = software;
  resetSoftwareCompositing();
}

function teardown(): void {
  for (const [k, d] of Object.entries(real)) {
    if (d) Object.defineProperty(globalThis, k, d);
    else delete g[k];
  }
  delete g.__UNSLOTH_SOFTWARE_COMPOSITING__;
  resetSoftwareCompositing();
}

const TWINKLE = [
  { computedOffset: 0, easing: "ease-in-out", composite: "auto", opacity: "0.12" },
  { computedOffset: 0.5, easing: "ease-in-out", composite: "auto", opacity: "0.5" },
  { computedOffset: 1, easing: "ease-in-out", composite: "auto", opacity: "0.12" },
];
const endless = (name: string, duration: number, delay = 0) =>
  new FakeAnimation(name, new FakeElement("span"), { duration, delay, iterations: Number.POSITIVE_INFINITY }, TWINKLE);

/** The progress an animation shows at time `t`, as the browser computes it from start time, duration and steps(). */
function shown(a: FakeAnimation, t: number): number {
  const n = Number(/^steps\((\d+)\)$/.exec(String(a.timing.easing))?.[1]);
  assert.ok(n > 0, `not stepped: ${a.timing.easing}`);
  const p = (((t - Number(a.startTime)) / a.timing.duration) % 1 + 1) % 1;
  return Math.floor(p * n + 1e-6) / n;
}

test("only software-composited Chromium steps on its compositor", () => {
  try {
    for (const [ua, software, want] of [[CHROME, true, true], [CHROME, false, false], [WEBKITGTK, true, false]] as const) {
      setup(ua, software);
      assert.equal(steps.compositorSteps(), want, `${ua} software=${software}`);
    }
  } finally {
    teardown();
  }
});

test("each endless decoration runs as a stepped copy the page never touches, all changing at the same 15 edges a second", () => {
  setup(CHROME, true);
  try {
    const bulb = endless("holiday-twinkle", 1600, -530);
    bulb.currentTime = 300;
    const glint = endless("holiday-glint", 5500, 1700);
    glint.currentTime = 2345;
    const spinner = endless("spin", 1500);
    const dialog = new FakeAnimation("holiday-dialog-fade", new FakeElement("div"), { duration: 300, delay: 0, iterations: 1 }, TWINKLE);
    page = [bulb, glint, spinner, dialog];
    const release = steps.stepDecorations();
    assert.deepEqual(page.map((a) => a.playState), ["paused", "paused", "running", "running"]);
    assert.equal(spinner.target.made.length + dialog.target.made.length, 0);
    const copies = [bulb, glint].map((a) => {
      assert.equal(a.target.made.length, 1);
      return a.target.made[0];
    });
    assert.equal(timers.size, 0, "nothing scheduled on the page");

    // Same phase as the animation it stands for, to half a step.
    for (const [a, copy] of [[bulb, copies[0]], [glint, copies[1]]] as const) {
      const rounds = copy.timing.duration / a.timing.duration;
      const at = ((shown(copy, time) * rounds) % 1) * a.timing.duration;
      const want = (((a.currentTime - a.timing.delay) % a.timing.duration) + a.timing.duration) % a.timing.duration;
      assert.ok(Math.abs(at - want) <= steps.STEP_MS, `${a.animationName}: at ${at}, want ${want}`);
    }

    // Over 12 s (two loops of the glint) the two change together: no more than 15 distinct frames a second.
    const changes = new Set<number>();
    let last = "";
    for (let t = time; t < time + 12_000; t += 1) {
      const now = copies.map((c) => shown(c, t)).join();
      if (last && now !== last) changes.add(t);
      last = now;
    }
    assert.ok(changes.size >= 178 && changes.size <= 181, `${changes.size} frames in 12 s`);

    release();
    assert.deepEqual(copies.map((c) => c.playState), ["idle", "idle"]);
    assert.deepEqual([bulb.playState, glint.playState], ["running", "running"]);
    release();
  } finally {
    teardown();
  }
});

test("a stepped copy keeps the animation's own curve, however many rounds make whole steps", () => {
  assert.equal(steps.wholeRounds(1600), 1);
  assert.equal(steps.wholeRounds(5500), 2);
  const { keyframes, timing } = steps.steppedCopy(TWINKLE as unknown as ComputedKeyframe[], { duration: 5500 });
  assert.deepEqual(keyframes.map((k) => k.offset), [0, 0.25, 0.5, 0.5, 0.75, 1]);
  assert.ok(keyframes.every((k) => k.easing === "ease-in-out" && !("computedOffset" in k)));
  assert.equal(timing.duration, 11_000);
  assert.equal(timing.easing, "steps(165)");
  const swing = steps.steppedCopy(TWINKLE as unknown as ComputedKeyframe[], { duration: 12_000, direction: "alternate" });
  assert.equal(swing.timing.direction, "alternate");
  assert.equal(swing.timing.easing, "steps(180)");
});

test("a palette, motion or mount change moves the copies with their CSS animations", () => {
  setup(CHROME, true);
  try {
    const release = steps.stepDecorations();
    const edge = endless("deco-twinkle", 4000);
    page.push(edge);
    emit("animationstart", { animationName: "spin" });
    assert.equal(timers.size, 0);
    emit("animationstart", { animationName: "deco-twinkle" });
    emit("animationstart", { animationName: "deco-twinkle" });
    assert.equal(timers.size, 1);
    flush();
    const [copy] = edge.target.made;
    assert.equal(copy.playState, "running");
    // A second look changes nothing.
    classChanged();
    flush();
    assert.equal(edge.target.made.length, 1);
    // "Reduce motion" retimes the CSS animation to one short run: the copy goes, the CSS animation ends itself.
    edge.timing = { ...edge.timing, iterations: 1, duration: 0.01 };
    classChanged();
    flush();
    assert.equal(copy.playState, "idle");
    assert.equal(edge.playState, "running");
    // Back on, then cancelled by another palette.
    edge.timing = { ...edge.timing, iterations: Number.POSITIVE_INFINITY, duration: 4000 };
    classChanged();
    flush();
    assert.equal(edge.target.made[1].playState, "running");
    edge.cancel();
    assert.equal(edge.target.made[1].playState, "idle");
    release();
    assert.equal(listeners.get("animationstart")?.size, 0);
  } finally {
    teardown();
  }
});

test("a canvas on the clock draws on the same grid in its timer, starting no page frame and touching no decoration", () => {
  setup(CHROME, true);
  try {
    const bulb = endless("holiday-twinkle", 1600);
    page = [bulb];
    const release = steps.stepDecorations();
    let frame: (() => void) | undefined;
    let asked = 0;
    g.requestAnimationFrame = (fn: () => void) => {
      frame = fn;
      return ++asked;
    };
    const waits: number[] = [];
    const timeout = g.setTimeout as (fn: () => void) => number;
    g.setTimeout = (fn: () => void, ms: number) => {
      waits.push(ms);
      return timeout(fn);
    };
    const draws: number[] = [];
    const stop = clock.onHolidayFrame((t) => draws.push(t));
    for (let i = 0; i < 30; i++) {
      // Timers run up to a vsync late.
      time += waits[waits.length - 1] + ((i * 5) % 16);
      flush();
    }
    assert.equal(asked, 0, "a frame of the page was started to draw a canvas");
    // Hidden, the next draw waits for the frame the browser holds back until the page is shown.
    (g.document as { hidden: boolean }).hidden = true;
    time += waits[waits.length - 1];
    flush();
    assert.deepEqual([asked, draws.length, timers.size], [1, 30, 0]);
    (g.document as { hidden: boolean }).hidden = false;
    time += 50 * steps.STEP_MS;
    frame?.();
    assert.deepEqual([asked, draws.length, timers.size], [1, 31, 1]);
    draws.pop();
    stop();
    assert.equal(timers.size, 0);
    const [copy] = bulb.target.made;
    assert.equal(draws.length, 30);
    for (const [i, t] of draws.entries()) {
      const offset = (t - Number(copy.startTime)) / steps.STEP_MS;
      assert.ok(Math.abs(offset - Math.round(offset)) < 1e-3, `draw ${i} is ${offset} steps from the bulb's start`);
      if (i > 0) assert.ok(Math.abs(t - draws[i - 1] - steps.STEP_MS) < 1e-3, `gap ${t - draws[i - 1]}`);
    }
    assert.equal(bulb.sets, 0);
    assert.equal(copy.playState, "running");
    assert.equal(bulb.target.made.length, 1);
    release();
  } finally {
    teardown();
  }
});

test("sparse snow without a GPU is one small layer per flake moved by the compositor, not a window-wide canvas", () => {
  setup(CHROME, true);
  try {
    const host = new FakeElement("div");
    const snow = createSnow(host as unknown as HTMLElement, { color: "#7fb9e0", still: false, software: true, sparse: true });
    assert.equal(snow?.renderer, "sprites");
    resized();
    const els = host.all();
    assert.ok(!els.some((e) => e.tag === "canvas"), "a canvas is on the page");
    const moved = els.filter((e) => e.made.length > 0);
    // 1440 x 900 has 8 flakes, each a clipping frame and its sheet of drawings.
    assert.equal(moved.length, 16);
    const frames = moved.filter((e) => /overflow:clip/.test(e.style.cssText));
    assert.equal(frames.length, 8);
    for (const e of frames) {
      const side = Number.parseFloat(e.style.width);
      assert.ok(side >= 8 && side <= 14 && e.style.height === e.style.width, `a flake's layer is ${e.style.width}`);
    }
    const edge = steps.stepEdge(time);
    for (const e of moved) {
      const [a] = e.made;
      assert.equal(a.startTime, edge);
      assert.equal(a.timing.easing, `steps(${sprites.RUN_STEPS})`);
      assert.ok(Math.abs(a.timing.duration / sprites.RUN_STEPS - 1000 / 15) < 1e-9);
      assert.equal(a.keyframes.length, sprites.RUN_STEPS + 1);
    }
    // One wake-up for the next 20 s run, which replaces this one.
    assert.equal(timers.size, 1);
    time += 19_000;
    flush();
    for (const e of moved) assert.deepEqual(e.made.map((a) => a.playState), ["idle", "running"]);
    // Hidden, nothing is rebuilt; shown again, it flies on.
    (g.document as { hidden: boolean }).hidden = true;
    flush();
    assert.equal(moved[0].made.length, 2);
    (g.document as { hidden: boolean }).hidden = false;
    emit("visibilitychange");
    assert.equal(moved[0].made.length, 3);
    snow?.destroy();
    assert.equal(host.children.length, 0);
    assert.equal(timers.size, 0);
    assert.ok(moved.every((e) => e.made.every((a) => a.playState === "idle")));
    assert.equal(listeners.get("visibilitychange")?.size, 0);
  } finally {
    teardown();
  }
});

test("a decoration that starts while the window is covered gets its stepped copy at the release", () => {
  setup(CHROME, true);
  try {
    const release = steps.stepDecorations();
    holdHoliday(true);
    const bulb = endless("holiday-twinkle", 1600);
    page = [bulb];
    emit("animationstart", { animationName: "holiday-twinkle" });
    flush();
    assert.deepEqual([bulb.playState, bulb.target.made.length], ["paused", 0]);
    holdHoliday(false);
    assert.equal(bulb.playState, "paused");
    assert.deepEqual(bulb.target.made.map((a) => a.playState), ["running"]);
    release();
  } finally {
    holdHoliday(false);
    teardown();
  }
});

test("sparse snow that starts while the window is covered is in place, still, and flies on at the release", () => {
  setup(CHROME, true);
  try {
    holdHoliday(true);
    const host = new FakeElement("div");
    const snow = createSnow(host as unknown as HTMLElement, { color: "#7fb9e0", still: false, software: true, sparse: true });
    resized();
    const moved = host.all().filter((e) => e.made.length > 0);
    assert.equal(moved.length, 16);
    assert.ok(moved.every((e) => e.made[0].playState === "paused"));
    assert.equal(timers.size, 0);
    time += 60_000;
    holdHoliday(false);
    for (const e of moved) {
      assert.deepEqual(e.made.map((a) => a.playState), ["idle", "running"]);
      assert.deepEqual(e.made[1].keyframes, e.made[0].keyframes);
    }
    snow?.destroy();
  } finally {
    holdHoliday(false);
    teardown();
  }
});

test("embers are drawn at every resize, which cleared them, also while the window is covered", () => {
  setup(CHROME, false);
  try {
    let clears = 0;
    let dots = 0;
    let paths = 0;
    const ctx: object = new Proxy({}, {
      get: (_, k) => () => {
        if (k === "clearRect") clears++;
        if (k === "fillRect") dots++;
        if (k === "fill" || k === "stroke") paths++;
        return ctx;
      },
      set: () => true,
    });
    FakeElement.prototype.getContext = () => ctx as never;
    holdHoliday(true);
    const embers = createEmbers(new FakeElement("div") as unknown as HTMLElement, { ambient: true });
    assert.equal(clears, 0);
    dots = 0; // the flame sprites
    for (const n of [1, 2]) {
      resized();
      assert.equal(clears, n);
      assert.ok(dots >= n * 12, `${dots} dots`);
    }
    // One filled path, and Chromium keeps a multisampled copy of the window-sized canvas.
    assert.equal(paths, 0);
    assert.equal(timers.size, 0);
    holdHoliday(false);
    // Two resizes of one tick: the frame clock alone would leave the second one empty.
    for (const n of [3, 4]) {
      resized();
      assert.equal(clears, n);
      assert.ok(dots >= n * 12, `${dots} dots`);
    }
    embers?.destroy();
  } finally {
    FakeElement.prototype.getContext = getContext;
    holdHoliday(false);
    teardown();
  }
});

test("with a GPU or outside Chromium sparse snow keeps its canvas", () => {
  for (const [ua, software] of [[CHROME, false], [WEBKITGTK, true]] as const) {
    setup(ua, software);
    try {
      const host = new FakeElement("div");
      const snow = createSnow(host as unknown as HTMLElement, { color: "#ffffff", still: false, software: true, sparse: true });
      assert.equal(snow?.renderer, "2d");
      assert.ok(host.all().some((e) => e.tag === "canvas"));
      snow?.destroy();
    } finally {
      teardown();
    }
  }
});

test("a moved flake is where the canvas drew it, to 1/16 px, on whole bitmap pixels", () => {
  const [f] = makeFlakes(1, false, true);
  const size = 7.3;
  for (const px of [1, 1.25, 1.5]) {
    const { place, drawing } = sprites.flight({ size, alpha: 1, path: (t, w, h) => flakeAt(f, t, w, h) }, 12, 1440, 900, px);
    const cell = Math.ceil(size * px) + 3;
    const xy = (k: Keyframe) => [...String(k.transform).matchAll(/(-?[\d.]+(?:e-?\d+)?)px/g)].map((m) => Number(m[1]) * px);
    for (const i of [0, 1, 150, 300]) {
      const at = flakeAt(f, 12 + i / 15, 1440, 900);
      for (const axis of [0, 1]) {
        const whole = xy(place[i])[axis];
        assert.ok(Math.abs(whole - Math.round(whole)) < 1e-6, `${whole} is not a whole pixel at ${px}x`);
        const phase = -xy(drawing[i])[axis] / cell;
        assert.ok(phase >= 0 && phase < sprites.PHASES && Math.abs(phase - Math.round(phase)) < 1e-6);
        const drawn = whole + 1 + phase / sprites.PHASES;
        assert.ok(Math.abs(drawn - (at[axis] - size / 2) * px) <= 1 / 16 + 1e-6, `off by ${drawn - (at[axis] - size / 2) * px}`);
      }
    }
  }
});

test("the holiday layer turns the compositor steps on while the app is dressed", () => {
  const src = readFileSync(new URL("../src/features/holiday/holiday-snow.tsx", import.meta.url), "utf8");
  assert.match(src, /useEffect\(\(\) => \(dressed \? stepDecorations\(\) : undefined\), \[dressed\]\)/);
});
