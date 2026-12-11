// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const grid = readFileSync(
  new URL("../src/features/monitor/monitor-grid.tsx", import.meta.url),
  "utf8",
);
const css = readFileSync(new URL("../src/index.css", import.meta.url), "utf8");

test("monitor cards reorder with pointer events, not HTML5 drag and drop", () => {
  assert.doesNotMatch(grid, /draggable=\{editing\}/);
  assert.doesNotMatch(grid, /onDragStart=\{\(event\)/);
  assert.doesNotMatch(grid, /dataTransfer/);
  assert.match(grid, /onPointerDown=\{startDrag\}/);
  // Window listeners: the reorder moves the dragged node, which drops capture.
  assert.match(grid, /window\.addEventListener\("pointermove", move\)/);
  assert.match(grid, /window\.addEventListener\("pointerup", end\)/);
  assert.match(grid, /elementsFromPoint\(pointer\.x, pointer\.y\)/);
  // A drag cut short by leaving edit mode or unmounting stops its frame loop.
  assert.match(grid, /if \(!editing\) \{\n\s+stopDrag\.current\?\.\(\);/);
  assert.match(
    grid,
    /useEffect\(\(\) => \(\) => stopDrag\.current\?\.\(\), \[\]\);/,
  );
  // The hide button must not start a drag.
  assert.match(grid, /closest\("\[data-no-drag\]"\)/);
  assert.match(
    grid,
    /aria-label=\{`Hide \$\{widget\.title\}`\}[\s\S]{0,400}data-no-drag=\{true\}/,
  );
});

test("the move and hide pill shows only on the hovered or focused card", () => {
  assert.match(grid, /"group\/frame @container\/page relative grid min-w-0"/);
  assert.match(
    grid,
    /pointer-events-none opacity-0 group-hover\/frame:pointer-events-auto group-hover\/frame:opacity-100 group-focus-within\/frame:pointer-events-auto group-focus-within\/frame:opacity-100/,
  );
  // Touch screens have no hover.
  assert.match(grid, /\[@media\(hover:none\)\]:opacity-100/);
});

test("the layout bar centers its buttons", () => {
  assert.match(grid, /md:grid md:grid-cols-\[1fr_auto_1fr\]/);
  assert.doesNotMatch(grid, /ml-auto flex items-center gap-2/);
});

test("glass pages flatten the Monitor's nested stat strips and frost the card controls", () => {
  const page =
    'html[data-glass][data-chat-wallpaper-workspace-ready] [data-wallpaper-route="page"] > [data-slot="sidebar-inset"] .monitor-page';
  assert.ok(
    css.includes(
      `${page} .elevated-card > :has(> [class~="bg-card"]) {\n  background-color: transparent;`,
    ),
  );
  assert.ok(
    css.includes(
      `${page} .elevated-card > * > [class~="bg-card"] {\n  background-color: transparent;`,
    ),
  );
  assert.ok(css.includes(`${page} [data-monitor-frame-controls] {`));
  assert.match(grid, /data-monitor-frame-controls=\{true\}/);
});
