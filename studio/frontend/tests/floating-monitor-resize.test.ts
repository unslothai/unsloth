// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  FLOATING_PANEL_POSITION_KEYS,
  readPanelWidth,
  resizedWidth,
} from "../src/hooks/floating-panel-position.ts";
import {
  clampMonitorScale,
  cornerScale,
  FLOATING_MONITOR_SCALE_MAX,
  FLOATING_MONITOR_SCALE_MIN,
} from "../src/components/floating-monitor-layout.ts";
import { readSrc } from "./helpers/kit.ts";

const BOUNDS = { min: 232, max: 520 };
const PANEL = { width: 256 };

test("a side edge follows the pointer, mirrored on the left", () => {
  const right = { ...PANEL, edges: { x: 1, y: 0 } } as const;
  const left = { ...PANEL, edges: { x: -1, y: 0 } } as const;
  assert.equal(resizedWidth(right, 40, BOUNDS), 296);
  assert.equal(resizedWidth(left, -40, BOUNDS), 296);
  assert.equal(resizedWidth(left, 40, BOUNDS), 232);
});

test("a corner only changes the width: the height follows the content", () => {
  const corner = { ...PANEL, edges: { x: 1, y: 1 } } as const;
  assert.equal(resizedWidth(corner, 40, BOUNDS), 296);
  const top = { ...PANEL, edges: { x: 0, y: -1 } } as const;
  assert.equal(resizedWidth(top, 40, BOUNDS), 256);
});

test("width stays inside min and max, and the max yields to a smaller min", () => {
  const right = { ...PANEL, edges: { x: 1, y: 0 } } as const;
  assert.equal(resizedWidth(right, 1000, BOUNDS), 520);
  assert.equal(resizedWidth(right, -1000, BOUNDS), 232);
  // No room at all (a corner against the viewport edge) keeps the floor, never below it.
  assert.equal(resizedWidth(right, 50, { min: 232, max: 100 }), 232);
});

test("a stored width is clamped, and junk is ignored", () => {
  const store = new Map<string, string>();
  const previous = globalThis.localStorage;
  globalThis.localStorage = {
    getItem: (key: string) => store.get(key) ?? null,
  } as Storage;
  try {
    const options = { minWidth: 232, maxWidth: 520, defaultWidth: () => 256, storageKey: "w" };
    assert.equal(readPanelWidth(options), null);
    store.set("w", "300");
    assert.equal(readPanelWidth(options), 300);
    store.set("w", "9000");
    assert.equal(readPanelWidth(options), 520);
    store.set("w", "abc");
    assert.equal(readPanelWidth(options), null);
    assert.equal(readPanelWidth(undefined), null);
  } finally {
    globalThis.localStorage = previous;
  }
});

test("the stored width is cleared with the stored positions", () => {
  assert.equal(FLOATING_PANEL_POSITION_KEYS.liveMonitorWidth, "unsloth_live_monitor_width");
  const monitor = readSrc("components/floating-monitor.tsx");
  assert.match(monitor, /storageKey: FLOATING_PANEL_POSITION_KEYS\.liveMonitorWidth/);
  assert.match(monitor, /data-edge=\{edge\}/);
  assert.doesNotMatch(monitor, /panel-scale/);
});

test("only a corner makes the card bigger: its scale follows its width inside fixed limits", () => {
  assert.equal(cornerScale(1, 256, 384), 1.5);
  assert.equal(cornerScale(1.5, 384, 256), 1);
  // From the default width a corner stops where a side does: 232 px and 520 px.
  assert.equal(cornerScale(1, 256, 100), FLOATING_MONITOR_SCALE_MIN);
  assert.equal(cornerScale(1, 256, 9000), FLOATING_MONITOR_SCALE_MAX);
  assert.equal(256 * FLOATING_MONITOR_SCALE_MIN, 232);
  assert.equal(256 * FLOATING_MONITOR_SCALE_MAX, 520);
  assert.equal(cornerScale(1.2, 0, 300), 1.2);
  for (const junk of [null, undefined, "2", Number.NaN, 0, -1]) {
    assert.equal(clampMonitorScale(junk), 1);
  }
});

test("a side stretches, the top or bottom edge adds height, and neither changes the scale", () => {
  const monitor = readSrc("components/floating-monitor.tsx");
  assert.match(monitor, /if \(edges\.x !== 0 && edges\.y !== 0\) \{[\s\S]*?kind: "corner"/);
  assert.match(monitor, /\} else if \(edges\.x === 0\) \{[\s\S]*?kind: "height"/);
  assert.match(monitor, /edge: "n", edges: \{ x: 0, y: -1 \}/);
  assert.match(monitor, /edge: "s", edges: \{ x: 0, y: 1 \}/);
  // Stored at scale 1, so a taller card keeps its shape when a corner scales it.
  assert.match(monitor, /contentMinHeightRef\.current = height \/ scaleRef\.current;/);
  assert.match(monitor, /minHeight: contentMinHeight \* scale/);
  // The hook re-seats the card for a height-only drag without touching the width.
  const hook = readSrc("hooks/use-floating-panel-layout.ts");
  assert.match(hook, /const vertical = session\.edges\.x === 0;/);
  assert.match(hook, /if \(!vertical\) \{\s*widthRef\.current = next;\s*setWidth\(next\);/);
  assert.match(hook, /if \(session\.edges\.x !== 0\) \{\s*try \{\s*localStorage\.setItem\(options\.storageKey/);
});

test("the node is scaled before the hook measures it, so no frame clips the content into a scrollbar", () => {
  const monitor = readSrc("components/floating-monitor.tsx");
  const move = monitor.slice(monitor.indexOf("function moveResize("), monitor.indexOf("function endResize("));
  assert.ok(move.indexOf("monitor.style.setProperty(name, String(value))") < move.indexOf("updateResize(event)"));
  assert.ok(move.indexOf("content.style.minHeight =") < move.indexOf("updateResize(event)"));
});

test("double-click on an edge clears the scale and the added height with the width", () => {
  const monitor = readSrc("components/floating-monitor.tsx");
  const reset = monitor.slice(monitor.indexOf("function resetSize("), monitor.indexOf("function resetSize(") + 400);
  assert.match(reset, /setScale\(1\);[\s\S]*setContentMinHeight\(null\);[\s\S]*resetWidth\(\);/);
  assert.match(monitor, /onDoubleClick=\{resetSize\}/);
  assert.equal(FLOATING_PANEL_POSITION_KEYS.liveMonitorScale, "unsloth_live_monitor_scale");
  assert.equal(FLOATING_PANEL_POSITION_KEYS.liveMonitorHeight, "unsloth_live_monitor_height");
});

test("the scale reaches every size in the card through the app's own scale variables", () => {
  const monitor = readSrc("components/floating-monitor.tsx");
  assert.match(monitor, /"--monitor-font-scale": "var\(--ui-font-scale, 1\)"/);
  assert.match(monitor, /"--ui-font-scale": `calc\(var\(--monitor-font-scale, 1\) \* \$\{scale\}\)`/);
  assert.match(monitor, /"--ui-space-scale": `calc\(var\(--monitor-space-scale, 1\) \* \$\{scale\}\)`/);
  // --spacing is resolved on :root, so the card has to restate it against its own scale.
  assert.match(monitor, /"--spacing": "calc\(0\.25rem \* var\(--ui-space-scale, 1\)\)"/);
  assert.match(monitor, /const scaleStyle = scale === 1 \? undefined : monitorScaleStyle\(scale\);/);
  assert.match(monitor, /defaultWidth: \(\) => MONITOR_RESIZE\.defaultWidth\(\) \* scaleRef\.current/);
});

test("drag, nudge and resize never run at once, and a squeezed monitor grows back to its default width", () => {
  const hook = readSrc("hooks/use-floating-panel-layout.ts");
  for (const name of ["startDrag", "nudge", "startResize"]) {
    const body = hook.slice(hook.indexOf(`function ${name}(`)).slice(0, 600);
    assert.match(body, /dragSessionRef\.current \|\|\s*resizeSessionRef\.current/, name);
  }
  assert.match(hook, /widthRef\.current \?\? resizeRef\.current\.defaultWidth\(\)/);
});

test("a drag never clamps the chosen width of a squeezed resizable panel", () => {
  const hook = readSrc("hooks/use-floating-panel-layout.ts");
  const drag = hook.slice(hook.indexOf("function startDrag("), hook.indexOf("dragSessionRef.current = {"));
  assert.match(drag, /!resizeRef\.current &&\s*Number\.isFinite\(inlineWidth\)/);
});
