// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { type Props, open } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";

type Component = (props: Props) => unknown;

/** What watches an element's size, to be told that it changed. */
const watchers = new Map<unknown, () => void>();
Object.assign(globalThis, {
  ResizeObserver: class {
    changed: () => void;
    constructor(changed: () => void) {
      this.changed = changed;
    }
    observe(element: unknown) {
      watchers.set(element, this.changed);
    }
    disconnect() {
      for (const [element, changed] of watchers)
        if (changed === this.changed) watchers.delete(element);
    }
  },
});

test("the open tab stays in view when the header gets narrower", async () => {
  const { view, load } = createShell();
  const { CreateHeader } = load<{ CreateHeader: Component }>(
    "create-layout.tsx",
  );
  const header = open(CreateHeader, () => ({
    kind: "audio",
    tools: { tools: [], value: "speak" },
  }));
  await header.settle();
  const row = {
    offsetLeft: 48,
    clientWidth: 218,
    scrollWidth: 218,
    scrollLeft: 0,
    querySelector: () => ({ offsetLeft: 210, offsetWidth: 56 }),
  };
  header.find("nav")[0].props.ref.current = row;
  view.getState().setFavorites(true);
  await header.settle();
  assert.equal(row.scrollLeft, 0);
  row.clientWidth = 190;
  watchers.get(row)?.();
  assert.equal(row.scrollLeft, 28);
  header.close();
  assert.equal(watchers.has(row), false);
});

test("the open tool stays in view when the bar of tools gets narrower", async () => {
  const { load } = createShell();
  const { ToolBar } = load<{ ToolBar: Component }>("create-tools.tsx");
  let value = "speak";
  const bar = open(ToolBar, () => ({ label: "Tools", tools: [], value }));
  await bar.settle();
  const row = {
    clientWidth: 600,
    scrollLeft: 0,
    querySelector: () => ({ offsetLeft: 400, offsetWidth: 100 }),
  };
  bar.find("div", { role: "toolbar" })[0].props.ref.current = row;
  value = "transcribe";
  await bar.settle();
  row.clientWidth = 300;
  watchers.get(row)?.();
  assert.equal(row.scrollLeft, 300);
});

test("settings opened over the page put the header behind them too, until they close", async () => {
  const element = (name: string, more: Props = {}) => {
    const attributes = new Set<string>();
    return {
      name,
      attributes,
      matches: (selector: string) => selector === `[data-${name}]`,
      setAttribute: (attribute: string) => attributes.add(attribute),
      removeAttribute: (attribute: string) => attributes.delete(attribute),
      ...more,
    };
  };
  const [head, wall, scrim] = [
    element("create-header"),
    element("wall"),
    element("scrim"),
  ];
  const page = {
    querySelectorAll: () => [head],
    querySelector: () => null,
    style: { setProperty() {}, removeProperty() {} },
  };
  const panel = element("panel", {
    closest: () => page,
    focus() {},
    contains: () => false,
  });
  Object.assign(panel, {
    parentElement: { clientWidth: 700, children: [wall, scrim, panel] },
  });
  Object.assign(globalThis, {
    HTMLElement: class {},
    document: { documentElement: {}, body: {}, activeElement: null },
    getComputedStyle: () => ({ fontSize: "16" }),
  });
  let scale = 1;
  const { view, load } = createShell({
    "@/hooks/use-media-rail-width": {
      MEDIA_RAIL_ROOT_ATTR: "data-media-rail-root",
      MEDIA_RAIL_WIDTH_MIN: 264,
      useMediaRailWidth: () => ({ max: 760, width: 336, scale }),
    },
  });
  const { CreatePanel } = load<{ CreatePanel: Component }>("create-layout.tsx");
  const settings = open(CreatePanel, () => ({
    kind: "images",
    title: "Image settings",
  }));
  await settings.settle();
  settings.find("aside")[0].props.ref.current = panel;
  scale = 1.1;
  await settings.settle();
  const behind = () =>
    [head, wall, scrim, panel]
      .filter(({ attributes }) => attributes.has("inert"))
      .map(({ name }) => name);
  view.getState().setPanelOpen(true);
  await settings.settle();
  assert.deepEqual(behind(), ["create-header", "wall"]);
  assert.match(
    settings.find("button", { "data-scrim": "" })[0].props.className,
    /(^| )-top-\(--create-top\) /,
  );
  view.getState().setPanelOpen(false);
  await settings.settle();
  assert.deepEqual(behind(), []);
});
