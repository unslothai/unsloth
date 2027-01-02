// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { SmallNode, createContainer } from "./helpers/small-dom.ts";
import * as React from "react";
import * as ReactDom from "react-dom";
import { createRoot } from "react-dom/client";
import * as jsxRuntime from "react/jsx-runtime";
import * as radix from "radix-ui";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { loose } from "./helpers/loose-stubs.ts";

const { act, createElement: h } = React;
Object.assign((globalThis as { window?: object }).window!, { setTimeout, clearTimeout });
const nothing = () => null;
const src = (path: string) => new URL(`../src/${path}`, import.meta.url);
const common = { react: React, "react/jsx-runtime": jsxRuntime };
const cn = (...names: unknown[]) => names.filter((name) => typeof name === "string").join(" ");

const ui = "@/components/ui";
const layer = loadWithStubs(src("components/ui/tooltip-modal-layer.ts"), common);
const tooltip = loadWithStubs<{ TooltipProvider: React.FC }>(src("components/ui/tooltip.tsx"), {
  ...common,
  "radix-ui": radix,
  [`${ui}/tooltip-modal-layer`]: layer,
  [`${ui}/tooltip-open-state`]: loadWithStubs(src("components/ui/tooltip-open-state.ts"), common),
  [`${ui}/touch-click`]: loadWithStubs(src("components/ui/touch-click.ts"), common),
  "@/lib/tooltip-pill": { roundIfSingleLine: () => undefined },
  "@/lib/utils": { cn },
});

const load = <T>(path: string, stubs: Record<string, unknown>) =>
  loadWithStubs<T>(src(path), loose({ ...common, [`${ui}/tooltip`]: tooltip, "@hugeicons/react": { HugeiconsIcon: nothing }, ...stubs }));

const find = (node: SmallNode, name: string): SmallNode | undefined =>
  node.nodeName === name ? node : node.childNodes.map((child) => find(child, name)).find(Boolean);
const within = (node: SmallNode | null, root: SmallNode): boolean =>
  node === root || (node?.parentNode ? within(node.parentNode, root) : false);
Object.assign(SmallNode.prototype, {
  querySelectorAll: () => [],
  contains(this: SmallNode, node: SmallNode) {
    return within(node, this);
  },
});
const handlers = (node: SmallNode) => {
  const key = Object.keys(node).find((name) => name.startsWith("__reactProps$"));
  return (key ? (node as unknown as Record<string, unknown>)[key] : {}) as Record<
    string,
    ((event: object) => void) | undefined
  >;
};
const send = (from: SmallNode, type: string, more: object = {}) => {
  const path: SmallNode[] = [];
  for (let node: SmallNode | null = from; node; node = node.parentNode) path.unshift(node);
  for (const node of path) {
    handlers(node)[type]?.({ target: from, currentTarget: node, pointerType: "mouse", buttons: 0, defaultPrevented: false, ...more });
  }
};
const rest = () => new Promise<void>((done) => setTimeout(done, 5));
/** The press of a mouse, which also focuses the button. */
const press = (button: SmallNode) => {
  send(button, "onPointerDown", { buttons: 1 });
  send(button, "onFocusCapture", { target: Object.assign(button, { matches: () => false }) });
};
const mount = async (element: React.ReactElement) => {
  const container = createContainer();
  const root = createRoot(container as never);
  await act(async () => root.render(h(tooltip.TooltipProvider, null, element)));
  return { container, close: () => act(async () => root.unmount()) };
};

const row = {
  kind: "cache",
  id: "cache:safetensors:unsloth%2Ftiny",
  repoId: "unsloth/tiny",
  repo: "tiny",
  owner: "unsloth",
  modelFormat: "safetensors",
  isGguf: false,
  bytes: 10,
  totalBytes: 10,
};
const rows = load<{ InventoryRow: React.FC<Record<string, unknown>> }>(
  "features/hub/catalog/models-catalog-rows.tsx",
  {
    "../hooks/use-arm-between-presses": loadWithStubs(src("features/hub/hooks/use-arm-between-presses.ts"), { ...common, "react-dom": ReactDom }),
    "@/features/hub": {
      classifyUnslothSupport: () => ({ status: "supported" }),
      formatBytes: String,
      useHfTokenStore: () => undefined,
    },
    "@/features/model-picker": {
      ModelRowMenu: nothing,
      pinCoversId: () => false,
      usePinnedModelsStore: () => [],
      useVllmAvailable: () => false,
      useVllmPlatform: () => null,
    },
    "@/lib/utils": { cn, formatCompact: String },
    "./owner-avatar": { OwnerAvatar: nothing },
    "../inventory": { DELETABLE_LOCAL_SOURCES: new Set(), useGgufVariantsCacheVersion: () => 0 },
  },
);

for (const compact of [true, false]) {
  const name = compact ? "an On Device row, split view," : "an On Device row";
  const draw = (opened: string[]) =>
    h(rows.InventoryRow, { row, compact, selected: false, isDataset: false, dimmed: false, deviceType: null, onSelect: (id: string) => opened.push(id) });

  test(`${name} keeps a press that comes right after the pointer`, async () => {
    const opened: string[] = [];
    const { container, close } = await mount(draw(opened));
    const pressed = find(container, "button")!;
    await act(async () => {
      send(pressed, "onPointerEnter");
      press(pressed);
      await rest();
    });
    assert.ok(within(pressed, container), "the pressed button was replaced, so the browser sends no click");
    await act(async () => handlers(pressed).onClick?.({}));
    assert.deepEqual(opened, [row.id]);
    await close();
  });

  test(`${name} gets its tooltip once the pointer rests, and the next press lands`, async () => {
    const opened: string[] = [];
    const { container, close } = await mount(draw(opened));
    assert.doesNotMatch(container.html, /data-slot="tooltip-trigger"/);
    await act(async () => {
      send(find(container, "button")!, "onPointerEnter");
      await rest();
    });
    assert.match(container.html, /data-slot="tooltip-trigger"/);
    const pressed = find(container, "button")!;
    await act(async () => {
      press(pressed);
      await rest();
    });
    assert.ok(within(pressed, container), "the pressed button was replaced, so the browser sends no click");
    await act(async () => handlers(pressed).onClick?.({}));
    assert.deepEqual(opened, [row.id]);
    await close();
  });

  test(`${name} stays as it is while its open menu is used`, async () => {
    const { container, close } = await mount(draw([]));
    const pressed = find(container, "button")!;
    const elsewhere = Object.assign(createContainer(), { matches: () => true });
    for (const type of ["onPointerEnter", "onPointerMove", "onFocusCapture"]) {
      await act(async () => {
        send(pressed, type, { target: elsewhere });
        await rest();
      });
      assert.ok(within(pressed, container), `${type} from the menu replaced the row, which closes the menu`);
    }
    await close();
  });
}
