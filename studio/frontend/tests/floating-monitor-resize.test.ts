// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  desiredPanelHeight,
  FLOATING_PANEL_POSITION_KEYS,
  readPanelWidth,
  resizedWidth,
} from "../src/hooks/floating-panel-position.ts";
import {
  clampMonitorScale,
  clampResizeWidthToHeight,
  cornerScale,
  createMonitorScaleSyncState,
  effectiveMonitorScale,
  FLOATING_MONITOR_SCALE_MAX,
  FLOATING_MONITOR_SCALE_MIN,
  resetMonitorScaleSyncState,
  stepMonitorScaleSync,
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
  assert.equal(cornerScale(1, 256, 100), FLOATING_MONITOR_SCALE_MIN);
  assert.equal(cornerScale(1, 256, 9000), FLOATING_MONITOR_SCALE_MAX);
  assert.equal(256 * FLOATING_MONITOR_SCALE_MIN, 232);
  assert.equal(256 * FLOATING_MONITOR_SCALE_MAX, 520);
  assert.equal(cornerScale(1.2, 0, 300), 1.2);
  for (const junk of [null, undefined, "2", Number.NaN, 0, -1]) {
    assert.equal(clampMonitorScale(junk), 1);
  }
});

test("every edge makes the card bigger or smaller: nothing stretches it", () => {
  const monitor = readSrc("components/floating-monitor.tsx");
  const begin = monitor.slice(monitor.indexOf("function beginResize("), monitor.indexOf("function moveResize("));
  assert.match(begin, /edges\.x !== 0\) \{/);
  assert.doesNotMatch(begin, /edges\.y/);
  assert.doesNotMatch(monitor, /edge: "n"|edge: "s"|minHeight: contentMinHeight/);
  assert.match(monitor, /clampMonitorScale\(width \/ \(MONITOR_RESIZE\.defaultWidth\(\) \* uiSpaceScale\)\);/);
  assert.match(monitor, /storeNumber\(FLOATING_PANEL_POSITION_KEYS\.liveMonitorWidth, null\);/);
  const end = monitor.slice(monitor.indexOf("function endResize("), monitor.indexOf("function resetSize("));
  assert.match(end, /finishResize\(event\);\s*if \(scaled\) \{[\s\S]*resetWidth\(\);/);
});

test("the node is scaled before the hook measures it, so no frame clips the content into a scrollbar", () => {
  const monitor = readSrc("components/floating-monitor.tsx");
  const move = monitor.slice(monitor.indexOf("function moveResize("), monitor.indexOf("function endResize("));
  assert.ok(move.indexOf("monitor.style.setProperty(name, String(value))") < move.indexOf("updateResize(event)"));
  assert.match(monitor, /scrollRef\.current\.style\.overflowY = "hidden";/);
});

test("double-click on an edge clears the scale with the width", () => {
  const monitor = readSrc("components/floating-monitor.tsx");
  const reset = monitor.slice(monitor.indexOf("function resetSize("), monitor.indexOf("function resetSize(") + 400);
  assert.match(reset, /setScale\(1\);[\s\S]*resetWidth\(\);/);
  assert.match(monitor, /onDoubleClick=\{resetSize\}/);
  assert.equal(FLOATING_PANEL_POSITION_KEYS.liveMonitorScale, "unsloth_live_monitor_scale");
});

test("the scale reaches every size in the card through the app's own scale variables", () => {
  const monitor = readSrc("components/floating-monitor.tsx");
  assert.match(monitor, /"--monitor-font-scale": "var\(--ui-font-scale, 1\)"/);
  assert.match(monitor, /"--ui-font-scale": `calc\(var\(--monitor-font-scale, 1\) \* \$\{scale\}\)`/);
  assert.match(monitor, /"--ui-space-scale": `calc\(var\(--monitor-space-scale, 1\) \* \$\{scale\}\)`/);
  assert.match(monitor, /"--spacing": "calc\(0\.25rem \* var\(--ui-space-scale, 1\)\)"/);
  assert.match(monitor, /const scaleStyle = scale === 1 \? undefined : monitorScaleStyle\(scale\);/);
  assert.match(monitor, /MONITOR_RESIZE\.defaultWidth\(\) \* uiSpaceScaleRef\.current \* scaleRef\.current/);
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

test("tall dual-GPU content stops growing at available viewport height, respecting non-zero top", () => {
  // Dual-GPU panel: ~710px tall at 256px width, inside an 880px constraints height (top = 0).
  const baseWidth = 256;
  const baseHeight = 710;
  const candidateWidth = 520;
  const naturalHeightAt520 = baseHeight * (candidateWidth / baseWidth);
  const clampedAtTopZero = clampResizeWidthToHeight({
    candidateWidth,
    startWidth: baseWidth,
    naturalHeight: naturalHeightAt520,
    availableHeight: 880,
    minWidth: 232,
    maxWidth: 520,
  });
  assert.ok(clampedAtTopZero > baseWidth && clampedAtTopZero < 320, `got ${clampedAtTopZero}`);
  assert.ok(Math.abs(clampedAtTopZero * (baseHeight / baseWidth) - 880) < 0.01);

  // When top > 0 (e.g. constraintsHeight = 928, top = 120 -> availableHeight = 808), cap uses constraintsHeight - top.
  const clampedWithOffsetTop = clampResizeWidthToHeight({
    candidateWidth,
    startWidth: baseWidth,
    naturalHeight: naturalHeightAt520,
    availableHeight: 928 - 120,
    minWidth: 232,
    maxWidth: 520,
  });
  assert.ok(clampedWithOffsetTop < clampedAtTopZero, `expected ${clampedWithOffsetTop} < ${clampedAtTopZero}`);
  assert.ok(Math.abs(clampedWithOffsetTop * (baseHeight / baseWidth) - 808) < 0.01);
});

test("short single-GPU content can still reach the full 520px maximum width", () => {
  const candidateWidth = 520;
  const naturalHeightAt520 = 350 * (candidateWidth / 256); // ~710.9px <= 868px
  assert.equal(
    clampResizeWidthToHeight({
      candidateWidth,
      startWidth: 256,
      naturalHeight: naturalHeightAt520,
      availableHeight: 868,
      minWidth: 232,
      maxWidth: 520,
    }),
    520,
  );
});

test("already-overflowing content cannot grow further on outward drag, but can still shrink to 232px", () => {
  const startWidth = 256;
  const startHeight = 950;
  const availableHeight = 880;

  // Outward drag must not grow past startWidth (and must not snap smaller).
  const outward = clampResizeWidthToHeight({
    candidateWidth: 320,
    startWidth,
    naturalHeight: startHeight * (320 / startWidth),
    availableHeight,
    minWidth: 232,
    maxWidth: 520,
  });
  assert.equal(outward, startWidth);

  // Inward drag shrinks smoothly down to 232px even while still overflowing.
  const inwardMid = clampResizeWidthToHeight({
    candidateWidth: 244,
    startWidth,
    naturalHeight: startHeight * (244 / startWidth),
    availableHeight,
    minWidth: 232,
    maxWidth: 520,
  });
  assert.equal(inwardMid, 244);

  const inwardFloor = clampResizeWidthToHeight({
    candidateWidth: 180,
    startWidth,
    naturalHeight: startHeight * (180 / startWidth),
    availableHeight,
    minWidth: 232,
    maxWidth: 520,
  });
  assert.equal(inwardFloor, 232);
});

test("minHeight never exceeds maxHeight during resize or reconciliation, and desiredPanelHeight reads unclipped content", () => {
  const scroll = { getBoundingClientRect: () => ({ height: 820 }) } as unknown as HTMLDivElement;
  const content = { getBoundingClientRect: () => ({ height: 1380 }) } as unknown as HTMLDivElement;
  assert.equal(desiredPanelHeight(880, scroll, content), 1440);

  const hook = readSrc("hooks/use-floating-panel-layout.ts");
  const update = hook.slice(hook.indexOf("function updateResize("), hook.indexOf("function finishResize("));
  assert.match(update, /maxHeight = Math\.max\(0, session\.constraintsHeight - top\);/);
  assert.match(update, /const minHeight = Math\.min\(height, maxHeight\);/);
  assert.match(update, /monitor\.style\.minHeight = `\$\{minHeight\}px`;/);
  assert.match(update, /monitor\.style\.maxHeight = `\$\{maxHeight\}px`;/);
  assert.doesNotMatch(update, /monitor\.style\.minHeight = `\$\{height\}px`;/);
  assert.match(update, /options\.constrainWidthForHeight/);

  const reconcile = hook.slice(hook.indexOf("const reconcileGeometry ="), hook.indexOf("reconcileRef.current = reconcileGeometry;"));
  assert.match(reconcile, /const nextMaxHeight = Math\.max\(0, constraintsBox\.height - restTop\);/);
  assert.match(reconcile, /minHeight: Math\.min\(\s*preferredHeightRef\.current \?\? monitorBox\.height,\s*nextMaxHeight,\s*\),/);
  assert.match(reconcile, /inlineMinHeight > clampedMaxHeight \+ 0\.5/);
});

test("persisted oversized scales clamp on hydration and viewport shrink, ignore 0x0 frames, and recover on expand", () => {
  const preferredScale = FLOATING_MONITOR_SCALE_MAX; // 2.03125
  const baseWidth = 256;
  const unitHeight = 710;

  // 1. Hydrate on dual-GPU 1707x960 (constraints 1675x880): clamps to ~1.239 without losing preferredScale.
  const hydrated = effectiveMonitorScale({
    preferredScale,
    currentScale: preferredScale,
    baseWidth,
    naturalHeight: unitHeight * preferredScale,
    constraintsWidth: 1675,
    constraintsHeight: 880,
  });
  assert.equal(hydrated, clampMonitorScale(880 / unitHeight));
  assert.ok(hydrated < 1.25 && hydrated > 1.2);

  // 2. Temporary small window (500x400): clamps down to minimum scale.
  const shrunk = effectiveMonitorScale({
    preferredScale,
    currentScale: hydrated,
    baseWidth,
    naturalHeight: unitHeight * hydrated,
    constraintsWidth: 500,
    constraintsHeight: 400,
  });
  assert.equal(shrunk, FLOATING_MONITOR_SCALE_MIN);

  // 3. Minimized / zero-sized viewport frame (0x0): keeps current scale safely.
  for (const [w, h] of [[0, 0], [1200, 0], [0, 800]] as const) {
    assert.equal(
      effectiveMonitorScale({
        preferredScale,
        currentScale: shrunk,
        baseWidth,
        naturalHeight: unitHeight * shrunk,
        constraintsWidth: w,
        constraintsHeight: h,
      }),
      shrunk,
    );
  }

  // 4. Narrow viewport clamps horizontally, then expanding recovers preferredScale.
  const narrow = effectiveMonitorScale({
    preferredScale,
    currentScale: hydrated,
    baseWidth,
    naturalHeight: 350 * hydrated,
    constraintsWidth: 300,
    constraintsHeight: 1200,
  });
  assert.equal(narrow, clampMonitorScale(300 / baseWidth));

  // 5. Expanding window back to tall viewport recovers the full preferred scale.
  const recovered = effectiveMonitorScale({
    preferredScale,
    currentScale: shrunk,
    baseWidth,
    naturalHeight: unitHeight * shrunk,
    constraintsWidth: 1920,
    constraintsHeight: 1600,
  });
  assert.equal(recovered, clampMonitorScale(preferredScale));

  // Hydration clears stale liveMonitorWidth when liveMonitorScale exists, and passive resize never writes localStorage.
  const monitor = readSrc("components/floating-monitor.tsx");
  const initFn = monitor.slice(monitor.indexOf("function initialScale("), monitor.indexOf("interface FloatingMonitorPanelProps"));
  assert.match(initFn, /if \(stored !== null\) \{\s*storeNumber\(FLOATING_PANEL_POSITION_KEYS\.liveMonitorWidth, null\);\s*return clampMonitorScale\(stored\);/);
  const syncEffect = monitor.slice(monitor.indexOf("const syncEffectiveScale ="), monitor.indexOf("// offsetWidth, not the bounding rect"));
  assert.match(syncEffect, /if \(isDegenerateBox\(constraintsBox\)\)/);
  assert.match(syncEffect, /stepMonitorScaleSync\(/);
  assert.doesNotMatch(syncEffect, /storeNumber\(|localStorage/);
});

test("double-click reset clears inline scaling CSS variables before synchronous geometry reconciliation", () => {
  const monitor = readSrc("components/floating-monitor.tsx");
  const clearStart = monitor.indexOf("function clearMonitorScaleStyle(");
  const clearFn = monitor.slice(clearStart, monitor.indexOf("function readStoredNumber(", clearStart));
  assert.match(clearFn, /monitor\.style\.removeProperty\(name\)/);
  const resetStart = monitor.indexOf("function resetSize(");
  const reset = monitor.slice(resetStart, monitor.indexOf("useLayoutEffect(", resetStart));
  assert.match(reset, /preferredScaleRef\.current = 1;/);
  assert.match(reset, /scaleRef\.current = 1;/);
  assert.match(reset, /resetMonitorScaleSyncState\(scaleSyncStateRef\.current\);/);
  assert.match(reset, /clearMonitorScaleStyle\(monitorRef\.current\);/);
  assert.ok(
    reset.indexOf("clearMonitorScaleStyle(monitorRef.current);") < reset.indexOf("resetWidth()"),
    "inline scale variables must be cleared before resetWidth() triggers synchronous reconcileGeometry()",
  );
});

test("sync oscillation guard settles wrap/unwrap drift, allows growth on genuine content shrink, and clears on viewport or manual resets", () => {
  const baseWidth = 256;
  const preferredScale = 1.6;
  const constraintsWidth = 1675;
  const constraintsHeight = 880;

  // 1. Wrap -> shrink -> unwrap -> grow cycle with float drift (1.2500 <-> 1.2548) settles cleanly.
  const state = createMonitorScaleSyncState();
  const shrunk = stepMonitorScaleSync(state, {
    preferredScale,
    currentScale: 1.2548,
    baseWidth,
    naturalHeight: 883.4, // wrapped line pushes height past constraintsHeight (880)
    constraintsWidth,
    constraintsHeight,
  });
  assert.equal(shrunk, 1.25);
  assert.equal(state.shrinkCeiling, 1.25);

  // Unwrapping at 1.2500 drops height enough that raw effective scale drifts to ~1.2548/1.255; latch blocks ping-pong.
  const afterUnwrap = stepMonitorScaleSync(state, {
    preferredScale,
    currentScale: 1.25,
    baseWidth,
    naturalHeight: 876.6,
    constraintsWidth,
    constraintsHeight,
  });
  assert.equal(afterUnwrap, null);
  assert.equal(state.settledHeight, 876.6);

  // Sub-pixel viewport jitter (<= 0.5px) and minor height jitter (<= 2px) keep the latch intact.
  const jittered = stepMonitorScaleSync(state, {
    preferredScale,
    currentScale: 1.25,
    baseWidth,
    naturalHeight: 875.5,
    constraintsWidth: constraintsWidth + 0.4,
    constraintsHeight: constraintsHeight + 0.4,
  });
  assert.equal(jittered, null);

  // 2. Genuine intrinsic content height reduction at the same viewport clears the latch and allows growth.
  const grownAfterContentShrink = stepMonitorScaleSync(state, {
    preferredScale,
    currentScale: 1.25,
    baseWidth,
    naturalHeight: 740,
    constraintsWidth,
    constraintsHeight,
  });
  assert.equal(grownAfterContentShrink, clampMonitorScale(880 / (740 / 1.25)));
  assert.ok(grownAfterContentShrink !== null && grownAfterContentShrink > 1.45);
  assert.equal(state.shrinkCeiling, null);

  // 3. Viewport shrink -> restore clears the latch and recovers preferredScale.
  const viewportShrunk = stepMonitorScaleSync(state, {
    preferredScale,
    currentScale: grownAfterContentShrink!,
    baseWidth,
    naturalHeight: 740 * (grownAfterContentShrink! / 1.25),
    constraintsWidth: 500,
    constraintsHeight: 400,
  });
  assert.equal(viewportShrunk, FLOATING_MONITOR_SCALE_MIN);
  assert.equal(state.shrinkCeiling, FLOATING_MONITOR_SCALE_MIN);

  const viewportRestored = stepMonitorScaleSync(state, {
    preferredScale,
    currentScale: viewportShrunk!,
    baseWidth,
    naturalHeight: 500 * viewportShrunk!,
    constraintsWidth: 1920,
    constraintsHeight: 1200,
  });
  assert.equal(viewportRestored, preferredScale);
  assert.equal(state.shrinkCeiling, null);

  // 4. Manual resize and double-click reset clear any latched ceiling before the next sync.
  const latched = createMonitorScaleSyncState();
  stepMonitorScaleSync(latched, {
    preferredScale: 2,
    currentScale: 1.5,
    baseWidth,
    naturalHeight: 1056,
    constraintsWidth,
    constraintsHeight,
  });
  assert.equal(latched.shrinkCeiling, 1.25);
  resetMonitorScaleSyncState(latched);
  assert.equal(latched.shrinkCeiling, null);
  assert.equal(latched.settledHeight, null);
  assert.equal(latched.settledScale, null);

  // After manual reset, growth at the same viewport is not capped by the cleared ceiling.
  const postResetGrowth = stepMonitorScaleSync(latched, {
    preferredScale: 1.6,
    currentScale: 1,
    baseWidth,
    naturalHeight: 500,
    constraintsWidth,
    constraintsHeight,
  });
  assert.equal(postResetGrowth, 1.6);

  const monitor = readSrc("components/floating-monitor.tsx");
  const end = monitor.slice(monitor.indexOf("function endResize("), monitor.indexOf("function resetSize("));
  assert.match(end, /resetMonitorScaleSyncState\(scaleSyncStateRef\.current\);/);
});
