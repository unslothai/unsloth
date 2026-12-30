// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { type Props, jsxRuntime, open, react } from "./helpers/component-view.ts";
import { readSrc, registerStoreStubResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerStoreStubResolver();

const { buildCachedInventoryRow } = await import("../src/features/hub/inventory/view-models.ts");
const { buildDiscoverRows } = await import("../src/features/hub/lib/view-models.ts");

const named = (own: object = {}) =>
  new Proxy(own, { get: (from, name) => (name in from ? Reflect.get(from, name) : String(name)) });
const load = (path: string, stubs: Record<string, unknown>) =>
  loadWithStubs<Record<string, (props: Props) => unknown>>(
    new URL(`../src/${path}`, import.meta.url),
    new Proxy({ react, "react/jsx-runtime": jsxRuntime, ...stubs } as Record<string, unknown>, {
      has: () => true,
      get: (from, name) => (name in from ? from[String(name)] : named()),
    }),
  );

test("a typed letter draws the search field, not the filters and menus beside it", async () => {
  let drawn: string[] = [];
  const memo = (component: (props: Props) => unknown) => {
    let was: { props: Props; out: unknown } | undefined;
    return (props: Props) => {
      if (was && Object.keys(props).every((name) => Object.is(props[name], was?.props[name]))) return was.out;
      drawn.push(component.name);
      was = { props, out: component(props) };
      return was.out;
    };
  };
  const { ModelsToolbar } = load("features/hub/catalog/models-toolbar.tsx", {
    react: { ...react, memo },
    "@/hooks/use-mobile": { useIsMobile: () => false },
    "@/lib/hf-endpoint": { useHubSource: () => "huggingface" },
    "@/lib/utils": { cn: () => "" },
    "../lib/recent-searches": named({ useRecentSearches: () => [] }),
    "../lib/view-models": { FORMAT_FILTER_OPTIONS: [{ value: "gguf", label: "GGUF" }] },
  });
  const same = { tab: "discover", resourceType: "models", formatFilter: "gguf", searchFilters: {} };
  const props: Props = { ...same, query: "", sortBy: "fresh" };
  const page = open(ModelsToolbar, () => ({ ...props }));
  const draws = async (next: Props) => {
    Object.assign(props, next);
    drawn = [];
    await page.settle();
    return drawn;
  };
  assert.deepEqual(await draws({}), ["ModelsToolbar", "ToolbarControls"]);
  assert.deepEqual(await draws({ query: "l" }), ["ModelsToolbar"]);
  assert.deepEqual(await draws({ sortBy: "likes" }), ["ModelsToolbar", "ToolbarControls"]);
});

test("the Hub hands its bar no function made anew on each draw", () => {
  const page = readSrc("features/hub/hub-page.tsx");
  for (const part of ["ModelsHeader", "ModelsToolbar", "OnDeviceFoldersDialog", "FreeUpSpaceDialog"]) {
    const from = page.indexOf(`<${part}`);
    assert.ok(from > 0, part);
    assert.doesNotMatch(page.slice(from, page.indexOf("/>", from)), /=>/, part);
  }
  const memo = (component: unknown) => ({ component });
  for (const [path, part] of [
    ["models-header", "ModelsHeader"],
    ["free-up-space-dialog", "FreeUpSpaceDialog"],
    ["on-device-folders-dialog", "OnDeviceFoldersDialog"],
    ["external-link-confirm-dialog", "ExternalLinkConfirmDialog"],
  ]) {
    const file = load(`features/hub/catalog/${path}.tsx`, { react: { ...react, memo } });
    assert.equal(typeof file[part], "object", part);
  }
});

test("another page of results keeps the rows already listed", () => {
  const result = (id: string) => ({ id, downloads: 1, likes: 1, isGguf: true });
  const cached = (partial: boolean) => [
    buildCachedInventoryRow(
      { repo_id: "Unsloth/A-GGUF", model_format: "gguf", size_bytes: 1, partial },
      "gguf",
    ),
  ];
  const first = [result("unsloth/a-GGUF"), result("unsloth/b-GGUF")];
  const more = [...first, result("unsloth/c-GGUF")];
  const built = new WeakMap();
  const page = buildDiscoverRows(first, cached(false), [], built);
  const both = buildDiscoverRows(more, cached(false), [], built);
  assert.equal(both[0], page[0]);
  assert.equal(both[1], page[1]);
  assert.deepEqual(both, buildDiscoverRows(more, cached(false), []));
  assert.deepEqual(both.map((row) => row.isAvailableOnDevice), [true, false, false]);
  // The page drops `built` with the inventory it was made from.
  assert.equal(buildDiscoverRows(first, cached(true), [], new WeakMap())[0].isPartialOnDevice, true);
  assert.match(
    readSrc("features/hub/hub-page.tsx"),
    /const builtDiscoverRows = useMemo\(\s*\(\) => \(\{\s*inventory: modelDiscoveryInventorySignature,\s*rows: new WeakMap<HfModelResult, DiscoverRow>\(\),\s*\}\),\s*\[modelDiscoveryInventorySignature\],/,
  );
});

test("a row builds its delete dialog at the first opening and keeps it for the closing", async () => {
  const { DeleteConfirmDialog } = load("features/hub/catalog/download-card.tsx", {
    "@/i18n": { useT: () => String },
  });
  const props: Props = { open: false, title: "Delete?", description: "", deleting: false };
  const page = open(DeleteConfirmDialog, () => ({ ...props }));
  const dialogs = async (isOpen: boolean) => {
    props.open = isOpen;
    await page.settle();
    return page.find("AlertDialog").map((dialog) => dialog.props.open);
  };
  assert.deepEqual(await dialogs(false), []);
  assert.deepEqual(await dialogs(true), [true]);
  assert.deepEqual(await dialogs(false), [false]);
});
