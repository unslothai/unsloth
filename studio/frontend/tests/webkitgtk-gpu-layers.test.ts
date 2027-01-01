// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// WebKitGTK holds GPU memory for a masked, blurred or scrolling layer's full box, even hidden.

import assert from "node:assert/strict";
import test from "node:test";

import postcss from "postcss";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { SCROLLER_PARKED_ATTR, resizeParkedScrollers, updateParkedScrollers } = await import(
  "../src/components/assistant-ui/offscreen-code-scroller.ts"
);

const css = postcss.parse(readSrc("index.css"));

function rule(match: (selector: string) => boolean): { selector: string; decls: Map<string, string>; rule: postcss.Rule } {
  const found: postcss.Rule[] = [];
  css.walkRules((r) => {
    if (match(r.selector)) found.push(r);
  });
  assert.equal(found.length, 1);
  const decls = new Map<string, string>();
  found[0].walkDecls((d) => {
    decls.set(d.prop, d.value);
  });
  return { selector: found[0].selector, decls, rule: found[0] };
}

const LINUX = "html.tauri.render-linux:not(.webkit-legacy-compositor)";
const SPLIT = `${LINUX}[data-glass]`;

test("WebKitGTK's glass sheet is cut into a column box and a caption box that meet at the cut", () => {
  const cut = rule((s) => s.startsWith(SPLIT) && s.endsWith("[data-run-settings-docked])")).decls.get("--glass-cut") ?? "";
  // Whole device pixels at usual scales, and past the blur's reach from the panel's left edge.
  assert.match(cut, /^round\(up, calc\(var\(--sidebar-width\) \+ var\(--radius-md\) \+ var\(--glass-blur\) \* 2\), 4px\)$/);
  const column = rule((s) => s.startsWith(`${LINUX}:is([data-glass], [data-glass-clear])`) && s.endsWith("::before")).decls;
  assert.equal(column.get("width"), "var(--glass-sheet, 100vw)");
  assert.equal(column.get("mask"), "none", "a mask holds a surface of its own");
  assert.match(column.get("clip-path") ?? "", /^shape\(\s*from 0 0,\s*hline to var\(--glass-cut, 100%\),/, "Transparent sets no cut");
  const caption = rule((s) => s.startsWith(SPLIT) && s.endsWith("::after")).decls;
  assert.equal(caption.get("inset"), "0 auto auto var(--glass-cut)");
  assert.match(caption.get("height") ?? "", /^calc\(var\(--studio-custom-titlebar-height\)/);
  assert.equal(caption.get("pointer-events"), "none");
  assert.doesNotMatch(caption.get("clip-path") ?? "", /inset/, "WebKit rounds the box's height, not the caption's");
  assert.match(caption.get("clip-path") ?? "", /100% var\(--studio-custom-titlebar-height\), 0 var\(--studio-custom-titlebar-height\)\)$/);
});

test("the caption box takes every glass fill, grain, sheen and pause the column box takes", () => {
  let shared = 0;
  css.walkRules((r) => {
    for (const selector of r.selectors) {
      if (!/ \[data-windows-glass-frame\](\[data-glass-moving\])?::before$/.test(selector) || selector.startsWith("html[data-glass-clear]")) continue;
      shared += 1;
      assert.ok(r.selectors.includes(selector.replace(/::before$/, "::after")), selector);
    }
  });
  assert.equal(shared, 5);
  const paused = rule((s) => s.includes("[data-glass-motion] [data-glass-moving]::before,"));
  assert.match(paused.selector, /\[data-windows-glass-frame\]\[data-glass-moving\]::after/);
  assert.equal(paused.decls.get("backdrop-filter"), "none");
});

test("docked Run settings and a lens keep the one shared sheet", () => {
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  assert.match(sheet, /frame\?\.setAttribute\("data-run-settings-docked", ""\);/);
  assert.equal(sheet.match(/removeAttribute\("data-run-settings-docked"\)/g)?.length, 2, "a moved frame and a closed panel");
  css.walkRules((r) => {
    if (!r.selector.startsWith(LINUX) || !r.selector.includes("[data-windows-glass-frame]")) return;
    assert.ok(r.selector.includes(':not([data-glass-lens-host], [data-run-settings-docked])'), r.selector);
  });
});

test("only an unscrolled welcome outside Compare drops the thread mask", () => {
  const mask = rule((s) => s.startsWith("html.tauri.render-linux[data-chat-welcome]") && s.includes(".aui-thread-viewport"));
  assert.match(mask.selector, /:not\(\[data-chat-compare\]\)/);
  assert.match(mask.selector, /\.aui-thread-viewport:not\(\[data-thread-scrolled\] \*/);
  const glass = rule((s) => s.startsWith("html.tauri.render-linux[data-glass][data-chat-welcome]") && s.endsWith(" :is(.unsloth-composer-surface, .glass-float-surface)"));
  assert.equal(glass.selector, `${mask.selector.replace("render-linux", "render-linux[data-glass]")} :is(.unsloth-composer-surface, .glass-float-surface)`);
  assert.equal(glass.decls.get("backdrop-filter"), "none");
});

test("a parked code body stops scrolling on screen only", () => {
  const parked = rule((s) => s.includes(`[${SCROLLER_PARKED_ATTR}]`));
  assert.equal(parked.decls.get("overflow"), "hidden");
  assert.equal((parked.rule.parent as postcss.AtRule).params, "screen");
});

function body(offsetWidth: number) {
  const attrs = new Set<string>();
  const vars = new Map<string, string>();
  return {
    attrs,
    vars,
    offsetWidth,
    clientWidth: Math.max(0, offsetWidth - 8),
    offsetHeight: 480,
    clientHeight: 474,
    hasAttribute: (n: string) => attrs.has(n),
    setAttribute: (n: string) => void attrs.add(n),
    removeAttribute: (n: string) => void attrs.delete(n),
    style: {
      setProperty: (n: string, v: string) => void vars.set(n, v),
      removeProperty: (n: string) => void vars.delete(n),
    },
  };
}
const seen = (target: ReturnType<typeof body>, isIntersecting: boolean) =>
  updateParkedScrollers([{ target: target as unknown as Element, isIntersecting }]);

test("out of reach it parks with borders the size of its scrollbars, and back in reach it is restored", () => {
  const el = body(722);
  seen(el, true);
  assert.equal(el.attrs.size, 0);
  seen(el, false);
  assert.ok(el.attrs.has(SCROLLER_PARKED_ATTR));
  assert.deepEqual([...el.vars.values()], ["8px", "6px"]);
  seen(el, true);
  assert.equal(el.attrs.size, 0);
  assert.equal(el.vars.size, 0);
});

test("a body that leaves and comes back in one delivery stays a scroller", () => {
  const el = body(722);
  const target = el as unknown as Element;
  updateParkedScrollers([
    { target, isIntersecting: false },
    { target, isIntersecting: true },
  ]);
  assert.equal(el.attrs.size, 0);
  updateParkedScrollers([
    { target, isIntersecting: true },
    { target, isIntersecting: false },
  ]);
  assert.ok(el.attrs.has(SCROLLER_PARKED_ATTR));
});

test("a parked body follows a column that adds or drops its horizontal scrollbar", () => {
  const el = body(722);
  seen(el, false);
  const resize = (width: number, scrollbar: number) => {
    Object.assign(el, { offsetWidth: width, clientWidth: width, clientHeight: 480 - scrollbar });
    resizeParkedScrollers([{ target: el as unknown as Element }]);
    assert.ok(el.attrs.has(SCROLLER_PARKED_ATTR));
    return el.vars.get("--parked-scrollbar-bottom");
  };
  assert.equal(resize(900, 0), "0px");
  assert.equal(resize(400, 6), "6px");
  // Parked, it shows no scrollbar: only a new width is worth measuring again.
  assert.equal(resize(400, 0), "6px");
});

test("a parked body is measured again when its lines start or stop to fit, at the same width", () => {
  const el = Object.assign(body(722), { scrollWidth: 1400 });
  const wrap = (on: boolean) => {
    Object.assign(el, { scrollWidth: on ? 714 : 1400, clientHeight: on ? 480 : 474 });
    resizeParkedScrollers([{ target: el as unknown as Element }]);
    assert.ok(el.attrs.has(SCROLLER_PARKED_ATTR));
    return el.vars.get("--parked-scrollbar-bottom");
  };
  seen(el, false);
  assert.equal(el.vars.get("--parked-scrollbar-bottom"), "6px");
  assert.equal(wrap(true), "0px");
  assert.equal(wrap(false), "6px");
  let measured = 0;
  Object.defineProperty(el, "offsetHeight", { get: () => (measured++, 480) });
  assert.equal(wrap(false), "6px");
  assert.equal(measured, 0);
});

test("a body in a detached row is left alone", () => {
  const el = body(0);
  seen(el, false);
  assert.equal(el.attrs.size, 0);
});
