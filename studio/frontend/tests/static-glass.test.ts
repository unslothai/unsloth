// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { readSrc } from "./helpers/kit.ts";

const glass = await import("../src/features/chat-background/static-glass.ts");
const { SOFTWARE_OVERRIDE_GLOBAL, resetSoftwareCompositing } = await import(
  "../src/features/chat-background/software-compositing.ts"
);
const CSS = readSrc("index.css");

test("the mirror band tiles the blur's reach exactly, each edge showing the backdrop folded back at that edge", () => {
  const w = 280;
  const h = 1000;
  const r = 44;
  const tiles = glass.mirrorTiles(w, h, r);
  assert.equal(tiles.length, 9);
  const area = tiles.reduce((n, t) => n + t.w * t.h, 0);
  assert.equal(area, (w + 2 * r) * (h + 2 * r), "no gap or overlap in the band");
  const centre = tiles.find((t) => !t.flipX && !t.flipY)!;
  assert.deepEqual([centre.x, centre.y, centre.sx, centre.sy], [0, 0, 0, 0]);
  // A point d pixels past an edge shows the backdrop d pixels inside it.
  const pick = (x: number, y: number) => {
    const t = tiles.find((t) => x >= t.x && x < t.x + t.w && y >= t.y && y < t.y + t.h)!;
    const u = x - t.x;
    const v = y - t.y;
    return [t.sx + (t.flipX ? t.w - 1 - u : u), t.sy + (t.flipY ? t.h - 1 - v : v)];
  };
  assert.deepEqual(pick(-1, 10), [0, 10]);
  assert.deepEqual(pick(-r, 10), [r - 1, 10]);
  assert.deepEqual(pick(w, 10), [w - 1, 10]);
  assert.deepEqual(pick(w + 5, h + 5), [w - 6, h - 6]);
  assert.deepEqual(pick(10, -3), [10, 2]);
  assert.deepEqual(glass.mirrorTiles(w, h, 0).length, 1, "no blur, no band");
});

test("the band reaches three standard deviations of the largest blur", () => {
  assert.equal(glass.blurReach("blur(14.3529px) saturate(1.9)"), 45);
  assert.equal(glass.blurReach("saturate(1.9)"), 0);
  assert.equal(glass.blurReach("blur(4px) blur(10px)"), 31);
});

test("only Chromium engines take the still copy: WebKit and Firefox repaint the window anyway", () => {
  const chrome = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36";
  const edge = `${chrome} Edg/146.0.0.0`;
  const webkitgtk = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";
  const firefox = "Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0";
  assert.equal(glass.chromiumEngine(chrome), true);
  assert.equal(glass.chromiumEngine(edge), true);
  assert.equal(glass.chromiumEngine(chrome.replace("Chrome/", "HeadlessChrome/")), true);
  assert.equal(glass.chromiumEngine(webkitgtk), false);
  assert.equal(glass.chromiumEngine(firefox), false);
});

test("the sidebar drops its live blur only while the copy is mounted, and stays positioned above it", () => {
  const rule = CSS.match(/\[data-slot="sidebar-inner"\]\[data-glass-static\] \{([^}]*)\}/);
  assert.ok(rule, "missing the static-glass sidebar rule");
  assert.match(rule[1], /position: relative;/);
  assert.match(rule[1], /backdrop-filter: none !important;/);
  assert.match(rule[1], /-webkit-backdrop-filter: none !important;/);
  assert.match(CSS, /\.glass-static \{[^}]*pointer-events: none;/);
  assert.match(CSS, /\.glass-static-tile \[data-static-no-after\]::after \{\s*content: none;/);
  // A transform, opacity animation or will-change would give the copy its own layer, re-blurred every frame again.
  const copyRules = [...CSS.matchAll(/\.glass-static[\w-]*[^{]*\{([^}]*)\}/g)].map((m) => m[1]).join("\n");
  assert.doesNotMatch(copyRules, /will-change|translateZ|translate3d|animation/);
  // Its spinners get their own layer instead, or each frame repaints the sidebar's grain over the copy.
  assert.match(CSS, /\[data-glass-static\] :is\(\.animate-spin, svg\.animate-spin > \*\) \{\s*will-change: transform;/);
});

// --- lifecycle, on a DOM just big enough for static-glass.ts ------------------------------------------

type Rect = { left: number; top: number; width: number; height: number };
class Style {
  setProperty(p: string, v: string) {
    (this as unknown as Record<string, string>)[p] = v;
  }
}
class El {
  attrs = new Map<string, string>();
  children: El[] = [];
  parentElement: El | null = null;
  style = new Style() as Style & Record<string, string>;
  className = "";
  pseudo: Record<string, Record<string, string>> = {};
  computed: Record<string, string> = { backgroundColor: "rgba(0, 0, 0, 0)", backgroundImage: "none", opacity: "1", backdropFilter: "none" };
  rect: Rect = { left: 0, top: 0, width: 0, height: 0 };
  tag: string;
  constructor(tag = "div", slot: string | null = null) {
    this.tag = tag;
    if (slot) this.attrs.set("data-slot", slot);
  }
  get firstChild(): El | null {
    return this.children[0] ?? null;
  }
  get isConnected(): boolean {
    let n: El = this;
    while (n.parentElement) n = n.parentElement;
    return n.tag === "html";
  }
  append(...kids: El[]): this {
    for (const k of kids) {
      k.parentElement = this;
      this.children.push(k);
    }
    return this;
  }
  insertBefore(kid: El, ref: El | null): void {
    kid.parentElement = this;
    const i = ref ? this.children.indexOf(ref) : this.children.length;
    this.children.splice(i, 0, kid);
  }
  remove(): void {
    if (!this.parentElement) return;
    this.parentElement.children = this.parentElement.children.filter((c) => c !== this);
    this.parentElement = null;
  }
  contains(other: El): boolean {
    for (let n: El | null = other; n; n = n.parentElement) if (n === this) return true;
    return false;
  }
  matches(sel: string): boolean {
    return sel.split(",").some((s) => {
      const parts = [...s.trim().matchAll(/\[([\w-]+)(?:="([^"]*)")?\]/g)];
      if (!parts.length || parts.map((m) => m[0]).join("") !== s.trim()) return false;
      return parts.every((m) => {
        const v = this.attrs.get(m[1]);
        return v !== undefined && (m[2] === undefined || v === m[2]);
      });
    });
  }
  closest(sel: string): El | null {
    for (let n: El | null = this; n; n = n.parentElement) if (n.matches(sel)) return n;
    return null;
  }
  all(): El[] {
    return this.children.flatMap((c) => [c, ...c.all()]);
  }
  querySelector(sel: string): El | null {
    if (sel.includes("video")) return this.all().find((e) => ["video", "canvas", "iframe"].includes(e.tag) || e.attrs.has("data-entering")) ?? null;
    return this.all().find((e) => e.matches(sel)) ?? null;
  }
  hasAttribute(n: string): boolean {
    return this.attrs.has(n);
  }
  getAttribute(n: string): string | null {
    return this.attrs.get(n) ?? null;
  }
  setAttribute(n: string, v: string): void {
    this.attrs.set(n, v);
  }
  removeAttribute(n: string): void {
    this.attrs.delete(n);
  }
  getBoundingClientRect(): Rect {
    return { ...this.rect };
  }
  cloneNode(): El {
    const c = new El(this.tag);
    c.className = this.className;
    return c;
  }
}

type Rec = { target: El; attributeName: string | null };
const observers: { cb: (records: Rec[]) => void; target: El }[] = [];
const listeners = new Map<string, Set<(e: { target: unknown }) => void>>();
let now = 0;
let intervals: { fn: () => void; ms: number; next: number }[] = [];
let dpr = 1;
let stored: string | null = null;

/** Whether the page is drawn without a GPU, as software-compositing.ts reads it. */
function drawnInSoftware(on: boolean) {
  Object.assign(globalThis, { [SOFTWARE_OVERRIDE_GLOBAL]: on });
  resetSoftwareCompositing();
}

function world() {
  drawnInSoftware(true);
  observers.length = 0;
  listeners.clear();
  intervals = [];
  now = 0;
  dpr = 1;
  stored = null;
  const html = new El("html");
  const body = new El("body");
  body.computed.backgroundColor = "rgb(254, 254, 253)";
  const workspace = new El("div", "sidebar-wrapper");
  const wallpaper = new El("div");
  wallpaper.className = "chat-wallpaper";
  const sidebar = new El("div", "sidebar");
  sidebar.attrs.set("data-variant", "sidebar");
  const container = new El("div", "sidebar-container");
  const host = new El("div", "sidebar-inner");
  host.computed.backdropFilter = "blur(14px) saturate(1.9)";
  html.append(body.append(workspace.append(wallpaper, sidebar.append(container.append(host)))));
  wallpaper.rect = { left: 0, top: 0, width: 1500, height: 1000 };
  for (const el of [sidebar, container, host]) el.rect = { left: 0, top: 0, width: 280, height: 1000 };
  const on = (type: string, fn: (e: { target: unknown }) => void) => {
    if (!listeners.has(type)) listeners.set(type, new Set());
    listeners.get(type)!.add(fn);
  };
  const off = (type: string, fn: (e: { target: unknown }) => void) => listeners.get(type)?.delete(fn);
  Object.assign(globalThis, {
    document: {
      documentElement: html,
      body,
      querySelector: (sel: string) => html.querySelector(sel),
      createElement: (tag: string) => new El(tag),
      addEventListener: on,
      removeEventListener: off,
    },
    window: {
      get devicePixelRatio() {
        return dpr;
      },
      setInterval: (fn: () => void, ms: number) => intervals.push({ fn, ms, next: now + ms }),
      clearInterval: () => (intervals = intervals.filter((t) => t.ms === Number.POSITIVE_INFINITY)),
      addEventListener: on,
      removeEventListener: off,
    },
    localStorage: { getItem: () => stored },
    setTimeout: (fn: () => void, ms: number) => {
      const t = { fn: () => {
        intervals = intervals.filter((x) => x !== t);
        fn();
      }, ms: Number.POSITIVE_INFINITY, next: now + ms };
      intervals.push(t);
      return t;
    },
    clearTimeout: (t: unknown) => (intervals = intervals.filter((x) => x !== t)),
    getComputedStyle: (el: El, pseudo?: string | null) => {
      const values: Record<string, string> = pseudo ? { content: "normal", ...el.pseudo[pseudo] } : el.computed;
      return { ...values, getPropertyValue: (p: string) => values[p] ?? "" };
    },
    MutationObserver: class {
      cb: (records: Rec[]) => void;
      constructor(cb: (records: Rec[]) => void) {
        this.cb = cb;
      }
      observe(target: El) {
        observers.push({ cb: this.cb, target });
      }
      disconnect() {
        const i = observers.findIndex((o) => o.cb === this.cb);
        if (i >= 0) observers.splice(i, 1);
      }
    },
    ResizeObserver: class {
      observe() {}
      disconnect() {}
    },
    Node: El,
  });
  Object.defineProperty(globalThis, "performance", { value: { now: () => now }, configurable: true });
  Object.defineProperty(globalThis, "navigator", {
    value: { userAgent: "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36" },
    configurable: true,
  });
  return { html, wallpaper, sidebar, container, host };
}
const advance = (ms: number) => {
  const end = now + ms;
  while (true) {
    const due = intervals.filter((t) => t.next <= end).sort((a, b) => a.next - b.next)[0];
    if (!due) break;
    now = due.next;
    due.next += due.ms;
    due.fn();
  }
  now = end;
};
const mutate = (target: El, ...attributeNames: string[]) => {
  const names = attributeNames.length ? attributeNames : [null];
  for (const o of observers.filter((o) => o.target === target)) o.cb(names.map((attributeName) => ({ target, attributeName })));
};
const fire = (type: string, target: El) => {
  for (const fn of listeners.get(type) ?? []) fn({ target });
};
const engaged = (w: ReturnType<typeof world>) =>
  w.host.hasAttribute(glass.STATIC_GLASS_ATTR) || w.container.hasAttribute(glass.STATIC_GLASS_ATTR);
const FRAME_MASK = "linear-gradient(black 0px, black 0px), linear-gradient(black 0px, black 0px)";
/** The Desktop's pinned layout: the frame's 100vw ::before carries the glass, cut to the column and title strip. */
function desktopFrame(w: ReturnType<typeof world>) {
  w.container.attrs.set("data-windows-glass-frame", "true");
  w.host.computed.backdropFilter = "none";
  w.container.pseudo["::before"] = {
    content: '""',
    backdropFilter: "blur(14px) saturate(1.9)",
    left: "0px",
    top: "0px",
    width: "1500px",
    height: "1000px",
    "mask-image": FRAME_MASK,
    "mask-size": "280px 100%, 1500px 34px",
  };
}

test("hidden Glass stops polling and checks display scale immediately on return", () => {
  const w = world();
  const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
  advance(1000);
  assert.ok(engaged(w));
  for (let i = 0; i < 50; i++) {
    Object.assign(document, { hidden: true });
    fire("visibilitychange", w.html);
    assert.equal(intervals.length, 0);
    dpr = 2;
    advance(1000);
    assert.ok(engaged(w));
    Object.assign(document, { hidden: false });
    fire("visibilitychange", w.html);
    fire("visibilitychange", w.html);
    assert.equal(intervals.length, 1);
    assert.ok(!engaged(w));
    dpr = 1;
    advance(1000);
    assert.ok(engaged(w));
  }
  stop();
  assert.equal(listeners.get("visibilitychange")?.size, 0);
  assert.equal(intervals.length, 0);
});

test("the copy replaces the live blur only once the layout has held still, under the sidebar, and stop() undoes it", () => {
  const w = world();
  const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
  assert.ok(!engaged(w), "never on the first look");
  advance(glass.STABLE_MS + 400);
  assert.ok(engaged(w));
  const layer = w.container.children[0];
  assert.equal(layer.className, "glass-static", "the copy is the container's first child, so it paints under the sidebar");
  assert.equal(w.container.children[1], w.host);
  assert.equal(layer.children[0].style.filter, "blur(14px) saturate(1.9)", "the copy takes the sidebar's own filter");
  assert.equal(layer.children[0].children.length, 9, "the backdrop and its eight mirror images");
  advance(5000);
  assert.equal(w.container.children.filter((c) => c.className === "glass-static").length, 1, "idempotent: one copy");
  stop();
  assert.ok(!engaged(w));
  assert.deepEqual(w.container.children, [w.host]);
  assert.equal(intervals.length, 0);
  assert.equal(observers.length, 0);
});

test("any change behind the sidebar hands it back to the live blur at once, and the copy returns once it settles", () => {
  const w = world();
  const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
  advance(1000);
  assert.ok(engaged(w));
  mutate(w.wallpaper);
  assert.ok(!engaged(w), "a wallpaper change drops the copy in the same task");
  advance(glass.STABLE_MS + 2);
  assert.ok(engaged(w), "rebuilt as soon as it has held still, not at the next poll");
  fire("transitionrun", w.sidebar);
  assert.ok(!engaged(w), "the sidebar sliding moves the copy with it: the live blur takes over");
  advance(1000);
  assert.ok(engaged(w));
  fire("transitionrun", new El());
  fire("animationstart", new El());
  assert.ok(engaged(w), "motion elsewhere, such as the sidebar's own spinner, keeps the copy");
  w.host.rect = { left: 0, top: 0, width: 300, height: 1000 };
  advance(300);
  assert.ok(!engaged(w), "a resized sidebar drops the stale copy at the next look");
  stop();
});

test("scaled windows drawn in software skip sidebar queries and resume after zoom returns to 1x", () => {
  const w = world();
  const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
  advance(1000);
  assert.ok(engaged(w));
  dpr = 2;
  const query = document.querySelector;
  try {
    document.querySelector = () => assert.fail("unnecessary sidebar search at 2x");
    advance(1000);
    assert.ok(!engaged(w));
  } finally {
    document.querySelector = query;
  }
  dpr = 1;
  advance(1000);
  assert.ok(engaged(w));
  stop();
});

for (const frame of [false, true]) {
  test(`with a GPU the copy stands in for the ${frame ? "Desktop frame's" : "sidebar's"} blur in scaled windows too`, () => {
    for (const scale of [1.25, 1.5, 2]) {
      const w = world();
      drawnInSoftware(false);
      if (frame) desktopFrame(w);
      dpr = scale;
      const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
      advance(1000);
      assert.ok(engaged(w), `at ${scale}x snow or a spinner over a live blur blurs all of it again on every step`);
      dpr = 1;
      fire("resize", w.html);
      assert.ok(!engaged(w), "a new scale rebuilds the copy");
      advance(1000);
      assert.ok(engaged(w));
      stop();
    }
  });
}

test("the live blur stays wherever the copy cannot match it", () => {
  const cases: [string, (w: ReturnType<typeof world>) => void][] = [
    ["a scaled or zoomed window drawn in software", () => (dpr = 1.25)],
    ["the user switched it off", () => (stored = "0")],
    ["a material without blur", (w) => (w.host.computed.backdropFilter = "none")],
    ["a wallpaper crossfade", (w) => w.wallpaper.append(Object.assign(new El(), { attrs: new Map([["data-entering", ""]]) }))],
    ["a video wallpaper", (w) => w.wallpaper.append(new El("video"))],
    ["an image painted between the wallpaper and the sidebar", (w) => (w.container.computed.backgroundImage = "url(x.png)")],
    ["the floating sidebar over the chat", (w) => w.sidebar.attrs.set("data-variant", "floating")],
    ["the unpinned Desktop sidebar held out over the chat", (w) => w.sidebar.attrs.set("data-collapsible", "zero")],
    ["the Desktop frame without glass", (w) => w.container.attrs.set("data-windows-glass-frame", "true")],
    ["the Desktop frame over docked Run settings", (w) => {
      desktopFrame(w);
      w.container.computed["--studio-chat-settings-docked-width"] = "320px";
    }],
  ];
  for (const [name, setup] of cases) {
    const w = world();
    setup(w);
    const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
    advance(2000);
    assert.ok(!engaged(w), name);
    assert.deepEqual(w.container.children, [w.host], name);
    stop();
  }
});

for (const frame of [false, true]) {
  test(`a liquid lens on the ${frame ? "Desktop frame" : "sidebar"} keeps its glass while the still copy stands in for the blur`, () => {
    const w = world();
    if (frame) desktopFrame(w);
    const el = frame ? w.container : w.host;
    const glassOf = () => glass.glassLayer(el as unknown as HTMLElement);
    el.attrs.set("data-glass-lens-host", "");
    const style = frame ? el.pseudo["::before"] : el.computed;
    style.backgroundColor = "rgb(1, 2, 3)";
    const live = glassOf();
    assert.equal(live?.filter, "blur(14px) saturate(1.9)");
    const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
    advance(1000);
    assert.ok(el.hasAttribute(glass.STATIC_GLASS_ATTR), "a spinner over a live blur blurs the whole sidebar again on every step");
    style.backdropFilter = "none";
    assert.deepEqual([glassOf()?.filter, glassOf()?.style.backgroundColor], [live?.filter, "rgb(1, 2, 3)"]);
    advance(5000);
    assert.ok(el.hasAttribute(glass.STATIC_GLASS_ATTR), "and nothing about the lens drops the copy again");
    stop();
    assert.equal(glassOf(), null, "a surface without glass has none");
  });
}

test("the lens takes its surface's glass through the still copy and follows it on and off", () => {
  const lens = readSrc("features/chat-background/lens.tsx");
  assert.match(lens, /const glass = glassLayer\(source\);/);
  assert.match(lens, /const blur = glass \? glass\.filter : "";/);
  assert.match(lens, /motion\.observe\(host, \{[^}]*attributeFilter: \[[^\]]*STATIC_GLASS_ATTR/);
});

test("a wallpaper pseudo-element the page turns off stays off in every copy, and turning it back on rebuilds them", () => {
  const w = world();
  w.wallpaper.pseudo["::after"] = { content: "none" };
  const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
  advance(1000);
  assert.ok(engaged(w));
  const copies = () => w.container.children[0].children[0].children.map((tile) => tile.children[0]);
  assert.equal(copies().length, 9);
  assert.ok(copies().every((c) => c.hasAttribute(glass.NO_PSEUDO_ATTR["::after"]) && !c.hasAttribute(glass.NO_PSEUDO_ATTR["::before"])));
  w.wallpaper.pseudo["::after"] = { content: '""' };
  advance(300);
  assert.ok(!engaged(w), "the header fade came back on the chat page: the stale copies go at the next look");
  advance(1000);
  assert.ok(engaged(w));
  assert.ok(copies().every((c) => !c.hasAttribute(glass.NO_PSEUDO_ATTR["::after"])));
  stop();
});

test("on the Desktop's pinned frame the copy spans the frame's glass, under its ::before and cut to the same shape", () => {
  const w = world();
  desktopFrame(w);
  const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
  advance(glass.STABLE_MS + 400);
  assert.ok(w.container.hasAttribute(glass.STATIC_GLASS_ATTR), "the frame, whose ::before had the blur, takes the attribute");
  assert.ok(!w.host.hasAttribute(glass.STATIC_GLASS_ATTR));
  const layer = w.container.children[0];
  assert.equal(layer.className, "glass-static");
  assert.equal(layer.style.zIndex, "0", "under the ::before at z-index 1, which keeps its fill and sheen");
  assert.equal(layer.style.width, "1500px", "the whole 100vw box the ::before blurs, so its edges mirror where Chromium's do");
  assert.equal(layer.style["mask-image"], FRAME_MASK);
  assert.equal(layer.style["mask-size"], "280px 100%, 1500px 34px");
  assert.equal(layer.children[0].style.filter, "blur(14px) saturate(1.9)");
  w.container.pseudo["::before"]["mask-size"] = "300px 100%, 1500px 34px";
  advance(300);
  assert.ok(!engaged(w), "a wider sidebar reshapes the frame's mask: the stale copy goes");
  advance(1000);
  assert.equal(w.container.children[0].style["mask-size"], "300px 100%, 1500px 34px");
  stop();
  assert.deepEqual(w.container.children, [w.host]);
});

test("the frame's ::before drops only its blur while the copy is mounted", () => {
  const rule = CSS.match(/\[data-windows-glass-frame\]\[data-glass-static\]::before \{([^}]*)\}/);
  assert.ok(rule, "missing the static-glass frame rule");
  assert.match(rule[1], /backdrop-filter: none !important;/);
  assert.doesNotMatch(rule[1], /background|content|z-index|mask/);
});

test("the copy is built while glass-motion.ts holds the live blur off, from the blur last seen", () => {
  const w = world();
  const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
  w.host.attrs.set("data-glass-moving", "");
  w.host.computed.backdropFilter = "none";
  advance(glass.STABLE_MS + 400);
  assert.ok(engaged(w));
  assert.equal(w.container.children[0].children[0].style.filter, "blur(14px) saturate(1.9)");
  mutate(w.html);
  assert.ok(!engaged(w));
  advance(2000);
  assert.ok(!engaged(w), "a theme or strength change may have changed the blur: wait to see it live");
  w.host.attrs.delete("data-glass-moving");
  advance(2000);
  assert.ok(!engaged(w), "a sidebar with no blur of its own gets no copy");
  w.host.computed.backdropFilter = "blur(20px)";
  advance(2000);
  assert.equal(w.container.children[0].children[0].style.filter, "blur(20px)");
  stop();
});

test("a modal opening or closing marks the wallpaper without changing its look, so the copy stays", () => {
  const w = world();
  const stop = glass.startStaticGlass(w.wallpaper as unknown as HTMLElement);
  advance(1000);
  const layer = w.container.children[0];
  mutate(w.wallpaper, "data-aria-hidden", "data-modal-lock-region");
  assert.ok(engaged(w));
  assert.equal(w.container.children[0], layer);
  mutate(w.wallpaper, "data-aria-hidden", "style");
  assert.ok(!engaged(w), "any other change still drops it");
  stop();
});
