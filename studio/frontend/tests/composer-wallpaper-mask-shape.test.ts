// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

const css = readSrc("index.css");
const start = css.indexOf("/* Masks the thread only inside the composer's rounded box");
const rule = css.slice(start, css.indexOf("\n}\n", start));

test("the wallpaper mask fades the thread at the composer or its tool status", () => {
  assert.ok(start >= 0);
  assert.match(
    rule,
    /#000 min\(calc\(100% - var\(--thread-composer-clip, 0px\)\), var\(--tool-status-mask-start, 100%\)\), transparent min\(calc\(100% - var\(--thread-composer-clip, 0px\) \+ var\(--fade\)\), var\(--tool-status-mask-end, 100%\)\)/,
  );
});

test("the visible status row supplies a fade above the composer", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /childWithSlot\(surface\?\.parentElement, "composer-tool-status"\)/);
  assert.match(thread, /toggleAttribute\("data-tool-status-overlay", statusTop !== null\)/);
  assert.match(thread, /statusTop === null \? "" : px\(box\.bottom - statusTop\)/);
  assert.match(css, /--tool-status-mask-end: calc\(100% - var\(--thread-tool-status-clip\)\);/);
  assert.match(css, /#000 var\(--tool-status-mask-start\), transparent var\(--tool-status-mask-end\)/);
});

test("text beside the composer and outside its top corners stays visible", () => {
  assert.equal(rule.match(/radial-gradient/g)?.length, 2);
  assert.match(rule, /left 0 bottom var\(--thread-composer-bottom, 0px\)/);
  assert.match(rule, /right 0 bottom var\(--thread-composer-bottom, 0px\)/);
  assert.match(rule, /left var\(--thread-composer-left, 0px\) bottom calc\(var\(--thread-composer-clip, 0px\) - var\(--radius\)\)/);
  assert.match(rule, /right var\(--thread-composer-right, 0px\) bottom calc\(var\(--thread-composer-clip, 0px\) - var\(--radius\)\)/);
});

test("the composer dock publishes every box variable the mask reads", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  for (const name of ["clip", "bottom", "left", "right", "radius", "fade"]) {
    assert.match(thread, new RegExp(`"--thread-composer-${name}"`));
  }
  assert.match(thread, /"calc\(2px \* var\(--ui-space-scale, 1\)\)"/);
});

test("the mask measures the composer after its insets are applied", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(
    thread,
    /"--composer-dock-inset-right", `\$\{inset\.right\}px`\);\n(?:\s*\/\/.*\n)?\s*syncComposerClip\(\);\n\s*\};/,
  );
});

const VARS = ["clip", "bottom", "left", "right", "radius", "fade"];

test("the composer box variables do not inherit, so a resize frame restyles the viewport and not every message", () => {
  for (const name of VARS) {
    assert.match(
      css,
      new RegExp(`@property --thread-composer-${name} \\{\\s*syntax: "\\*";\\s*inherits: false;\\s*\\}`),
    );
  }
  assert.doesNotMatch(rule, /--(clip|below):/);
});

test("the composer dock writes the box variables on the viewport and the cover that read them", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /return cover \? \[viewport, cover\] : \[viewport\];/);
  assert.match(thread, /for \(const el of measured\(\)\) THREAD_COMPOSER_VARS\.forEach\(\(name, i\) => el\.style\.setProperty\(name, values\[i\]\)\)/);
  assert.match(thread, /for \(const el of measured\(\)\) for \(const name of THREAD_COMPOSER_VARS\) el\.style\.removeProperty\(name\);/);
  assert.equal(thread.match(/^\s+clearComposerVars\(\);$/gm)?.length, 2, "on an empty thread and on unmount");
  assert.doesNotMatch(thread, /root\.style\.(setProperty|removeProperty)\(name/);
});

const coverAt = css.indexOf("html[data-glass-plain][data-glass-motion]:not(");
const coverRule = css.slice(coverAt, css.indexOf("\n}\n", coverAt));

test("plain glass drops the thread's mask only where the cover replaces it", () => {
  assert.ok(coverAt > start, "after the mask rule");
  const selector = coverRule.slice(0, coverRule.indexOf("{"));
  assert.match(coverRule, /\{\s*mask-image: none;\s*isolation: isolate;/);
  assert.match(coverRule, /& ~ \.thread-glass-cover \{[^}]*display: block;/, "one selector does both");
  assert.match(css, /\n\.thread-glass-cover \{ display: none; \}/);
  for (const kept of [
    '[data-glass="macos"]',
    "[data-glass-clear]",
    "[data-chat-welcome]",
    "[data-chat-compare]",
    "[data-tool-status-overlay]",
    ".chat-full-view-dock *",
    ".character-novel-dialogue *",
    ".character-stage-layout *",
    "[data-chat-content-root][data-wallpaper-ready] *",
  ]) {
    assert.ok(selector.includes(kept), `${kept} keeps the mask: something other than an opaque page colour is behind the thread`);
  }
});

test("only glass without a GPU mounts the cover, and one mounted later takes the dock's measures", () => {
  const material = readSrc("features/chat-background/material.ts");
  assert.match(
    material,
    /material !== "solid" && material !== "transparent" && material !== "macos" && softwareCompositing\(\)/,
  );
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /const needed = useThreadGlassCover\(\);[\s\S]*?if \(!needed\) return null;/);
  assert.match(thread, /ref\.current\.style\.setProperty\(name, viewport\.style\.getPropertyValue\(name\)\)/);
});

test("every holiday scene keeps the mask", () => {
  const scenes = readSrc("../../../tests/studio/_appearance_coverage.py").match(/PALETTE_EFFECTS = \(([^)]*)\)/)?.[1];
  const names = [...(scenes ?? "").matchAll(/"([^"]+)"/g)].map((m) => m[1]);
  assert.ok(names.length >= 5);
  for (const name of names) assert.ok(coverRule.includes(`[data-palette="${name}"]`), name);
});

test("the cover paints exactly what the mask hides: header, composer box with round top corners, strip below it", () => {
  const decl = (name: string) => coverRule.match(new RegExp(`${name}:([^;]*);`))?.[1].replace(/\s+/g, " ").trim() ?? "";
  const split = (value: string) => value.split(/,(?![^(]*\))(?![^(]*\([^()]*\)[^(]*\))/).map((v) => v.trim());
  assert.equal(coverRule.match(/(?:linear|radial)-gradient\(/g)?.length, 5);
  const position = split(decl("background-position"));
  assert.deepEqual(position, [
    "0 0",
    "left var(--cover-left) bottom 0",
    "left calc(var(--cover-left) + var(--cover-radius)) bottom calc(var(--cover-clip) - var(--cover-radius))",
    "left var(--cover-left) bottom calc(var(--cover-clip) - var(--cover-radius))",
    "right var(--cover-right) bottom calc(var(--cover-clip) - var(--cover-radius))",
    "0 100%",
  ]);
  const image = decl("background-image");
  assert.match(image, /^var\(--chat-header-fade-fill\),/);
  assert.equal(
    decl("--cover-header"),
    "calc(var(--thread-header-offset, calc(-1 * var(--chat-header-fade-tail))) + var(--chat-header-fade-tail))",
  );
  assert.match(image, /radial-gradient\(circle at 100% 100%, var\(--background\) var\(--cover-radius\), transparent calc\(var\(--cover-radius\) \+ 1px\)\)/);
  assert.match(image, /radial-gradient\(circle at 0 100%, var\(--background\) var\(--cover-radius\), transparent calc\(var\(--cover-radius\) \+ 1px\)\)/);
  assert.match(decl("background-size"), /^calc\(100% - min\(var\(--thread-scrollbar-gutter, 10px\), var\(--classic-scrollbar-width, 0px\)\)\)/, "a classic scrollbar stays visible");
  assert.equal(decl("background-repeat"), "no-repeat");
});

test("the header mask hides exactly what the painted fade covers, stop for stop", () => {
  const fill = css.match(/--chat-header-fade-fill: linear-gradient\(([\s\S]*?)\n {2}\);/)?.[1] ?? "";
  const painted = [
    [24, 100],
    ...[...fill.matchAll(/var\(--background\) (\d+)%, transparent\) (\d+)%/g)].map((m) => [+m[2], +m[1]]),
    [100, 0],
  ];
  assert.match(fill, /var\(--background\) 24%,/);
  assert.deepEqual(painted, [[24, 100], [38, 95], [52, 75], [75, 22], [90, 4], [100, 0]]);
  const stops = css.match(/--thread-header-mask-stops:([\s\S]*?);/)?.[1] ?? "";
  const masked = [...stops.matchAll(/(transparent|#000|rgb\(0 0 0 \/ (\.\d+)\)) (?:calc\(var\(--thread-fade-end\) - (\.\d+)|var\(--thread-fade-end\))/g)].map((m) => [
    Math.round(100 - Number(m[3] ?? 0) * 100),
    Math.round(100 - (m[1] === "transparent" ? 0 : Number(m[2] ?? 1)) * 100),
  ]);
  assert.deepEqual(masked, painted);
});

test("the cover gets the measured scrollbar gutter wherever the viewport does: the property does not inherit", () => {
  assert.match(css, /@property --thread-scrollbar-gutter \{\s*syntax: "<length>";\s*inherits: false;/);
  assert.match(readSrc("app/provider.tsx"), /":is\(\.aui-thread-viewport, \.thread-glass-cover, [^"]*\{\}"/);
});

test("the cover sits over the thread and under the composer, on the viewport's own box", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const viewport = thread.indexOf('"aui-thread-viewport aui-stream-viewport');
  const cover = thread.indexOf("<ThreadGlassCover />");
  const dock = thread.indexOf("<ThreadComposerDock");
  assert.ok(viewport > 0 && viewport < cover && cover < dock);
  const offset = "[--thread-header-offset:calc(var(--studio-content-top-inset,0px)-var(--studio-chat-scroller-top,0px)+var(--studio-chat-header-height,48px))]";
  assert.equal(thread.split(offset).length - 1, 2, "the same header offset on both");
  const at = thread.indexOf('className="thread-glass-cover');
  const classes = thread.slice(at, thread.indexOf("/>", at));
  assert.match(classes, /pointer-events-none absolute inset-x-0 bottom-0 top-\[var\(--studio-chat-scroller-top,0px\)\]/);
});
