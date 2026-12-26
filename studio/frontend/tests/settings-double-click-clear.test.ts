// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { createContainer } from "./helpers/small-dom.ts";
import * as React from "react";
import { createRoot } from "react-dom/client";
import * as jsxRuntime from "react/jsx-runtime";
import * as discovery from "../src/hooks/system-discovery.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { act, createElement: h } = React;
const settings = (path: string) =>
  new URL(`../src/features/settings/${path}`, import.meta.url);

type Entry = Record<string, unknown> & { key: string };
const entry = (key: string, sizeBytes: number, more = {}): Entry => ({
  key,
  group: "packages",
  optIn: false,
  paths: [`/cache/${key}`],
  sizeBytes,
  entryCount: sizeBytes > 0 ? 1 : 0,
  present: true,
  purgeable: true,
  blockedReason: null,
  ...more,
});
const inventory = (caches: Entry[]) => ({
  caches,
  totalBytes: 0,
  reclaimableBytes: 0,
  freeBytes: 1,
  totalDiskBytes: 2,
  refreshing: false,
});

type Purge = (keys: string[]) => Promise<unknown>;

/** The real rows and hook in real React; `buttons` lists every button from top to bottom. */
async function mount(first: unknown, purgeCaches: Purge, breakdown?: () => Promise<unknown>) {
  const Plain = ({ children }: { children?: React.ReactNode }) =>
    h("div", null, children);
  type Press = { label: string; click: () => void; disabled: boolean };
  let drawn: Press[] = [];
  const Button = (props: {
    children?: React.ReactNode;
    disabled?: boolean;
    onClick?: () => void;
  }) => {
    const label = String(React.Children.toArray(props.children).at(-1));
    // The details button is the first one of the list.
    if (/details/i.test(label)) drawn = [];
    drawn.push({
      label,
      click: () => !props.disabled && props.onClick?.(),
      disabled: props.disabled === true,
    });
    return h("button", null, props.children);
  };
  const t = (key: string) => key.split(".").at(-1) ?? key;
  const module = loadWithStubs<{
    useCacheStorage: () => Record<string, unknown> & { measured: number };
    CacheStorageRows: React.FC<{ cache: unknown }>;
  }>(settings("components/cache-storage-rows.tsx"), {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@/components/ui/button": { Button },
    "@/components/ui/dialog": {
      Dialog: () => null,
      DialogContent: Plain,
      DialogDescription: Plain,
      DialogFooter: Plain,
      DialogHeader: Plain,
      DialogTitle: Plain,
    },
    "@/features/hub/stores/inventory-events": {
      bumpInventoryVersion: () => undefined,
      getInventoryVersion: () => 0,
      useInventoryVersion: () => 0,
    },
    "@/i18n": { useT: () => t },
    "@/lib/toast": { toast: { success() {}, warning() {}, error() {} } },
    "@/lib/hugeicons-derived": {},
    "@hugeicons/react": { HugeiconsIcon: () => null },
    "../api/caches": {
      loadCacheInventory: async () => first,
      loadCacheBreakdown: breakdown,
      bulkPurgeKeys: () => [],
      purgeCaches,
    },
    "./hf-cache-model-clear": { HfCacheModelClear: () => null },
    "./npu-model-clear": {
      NpuModelClear: () => null,
      refreshNpuCatalogIfListed: () => undefined,
    },
    "./storage-overview": { SettingsCardRow: Plain },
  });
  const seen = { measured: 0 };
  const Page = () => {
    const cache = module.useCacheStorage();
    seen.measured = cache.measured;
    return h(module.CacheStorageRows, { cache });
  };
  const container = createContainer();
  const root = createRoot(container as unknown as Element);
  await act(async () => root.render(h(Page)));
  const press = (label: string, nth = 0) =>
    act(async () => drawn.filter((button) => button.label === label)[nth].click());
  return {
    container,
    press,
    seen,
    clears: () => drawn.filter((button) => button.label === "clearOneAction"),
  };
}

for (const [state, after] of [
  ["empty", entry("uv", 0)],
  ["gone", entry("uv", 0, { present: false })],
] as const) {
  test(`a double click on Clear clears one cache when its folder is ${state} afterwards`, async () => {
    const purged: string[] = [];
    const page = await mount(
      inventory([entry("pip", 20), entry("uv", 30), entry("npm", 10)]),
      async (keys) => {
        purged.push(...keys);
        return {
          results: [],
          freedBytes: 30,
          inventory: inventory([entry("pip", 20), after, entry("npm", 10)]),
        };
      },
    );
    await page.press("detailsAction");
    await page.press("clearOneAction", 0);
    await page.press("clearOneAction", 0);
    assert.deepEqual(purged, ["uv"]);
    assert.deepEqual(
      page.clears().map((button) => button.disabled),
      [true, false, false],
    );
    // Opened again, the list is by size once more.
    await page.press("hideDetailsAction");
    await page.press("detailsAction");
    await page.press("clearOneAction", 0);
    assert.deepEqual(purged, ["uv", "pip"]);
  });
}

test("open model folders stay on screen while a Clear below them is measured", async () => {
  let answer: (rows: unknown[]) => void = () => undefined;
  const page = await mount(
    inventory([entry("hf_hub", 90), entry("uv", 30)]),
    async () => ({
      results: [],
      freedBytes: 30,
      inventory: inventory([entry("hf_hub", 90), entry("uv", 0)]),
    }),
    () => new Promise((resolve) => (answer = resolve)),
  );
  await page.press("detailsAction");
  await page.press("showFolders");
  await act(async () => answer([{ name: "models--Org--Model", path: "/m", sizeBytes: 90 }]));
  assert.match(page.container.textContent, /Org\/Model/);
  await page.press("clearOneAction", 1);
  assert.match(page.container.textContent, /Org\/Model/);
  await act(async () => answer([{ name: "models--Org--Other", path: "/o", sizeBytes: 80 }]));
  assert.match(page.container.textContent, /Org\/Other/);
});

test("a Clear asks for the free space again, also with live updates off", async () => {
  const page = await mount(inventory([entry("uv", 30)]), async () => ({
    results: [],
    freedBytes: 30,
    inventory: inventory([entry("uv", 0)]),
  }));
  const before = page.seen.measured;
  await page.press("detailsAction");
  await page.press("clearOneAction");
  assert.equal(page.seen.measured, before + 1);

  let free = 5;
  const answers: (() => void)[] = [];
  const system = loadWithStubs<{
    useSystemInfo: (options: object) => { disk?: { free_gb: number } };
  }>(new URL("../src/hooks/use-system.ts", import.meta.url), {
    react: React,
    "@/features/auth": {
      authFetch: () => {
        const disk = { free_gb: free };
        return new Promise((resolve) =>
          answers.push(() => resolve({ ok: true, json: async () => ({ disk }) })),
        );
      },
    },
    "@/config/env": { refreshDeviceTypeAfterSystemInfo: () => undefined },
    "../features/hub/lib/abort-signals": {
      disposableTimeoutSignal: () => ({ dispose() {} }),
    },
    "./system-discovery": discovery,
    "./gpu-vram": {},
  });
  let shown: number | undefined;
  const Free = ({ revision }: { revision: number }) => {
    shown = system.useSystemInfo({ revision }).disk?.free_gb;
    return null;
  };
  const root = createRoot(createContainer() as unknown as Element);
  await act(async () => root.render(h(Free, { revision: 0 })));
  // The first read is still under way when the cache is cleared: its answer is the old number.
  free = 35;
  await act(async () => root.render(h(Free, { revision: 1 })));
  await act(async () => answers.shift()?.());
  await act(async () => answers.shift()?.());
  assert.equal(shown, 35);
  await act(async () => root.unmount());

  const tab = readFileSync(settings("tabs/resources-tab.tsx"), "utf8");
  assert.match(tab, /useSystemInfo\(\{[^}]*revision: cache\.measured/);
});

test("lists that delete without asking ignore the second half of a double click", async () => {
  const { onceOnDoubleClick } = await import("../src/lib/repeated-click.ts");
  let deleted = 0;
  const click = onceOnDoubleClick(() => (deleted += 1));
  click({ detail: 1 });
  click({ detail: 2 });
  assert.equal(deleted, 1);
  click({ detail: 1 });
  // A key press has no click count.
  click({ detail: 0 });
  assert.equal(deleted, 3);
  for (const [path, action] of [
    ["components/archived-chats-dialog.tsx", "requestDelete([item])"],
    ["components/learned-memory-section.tsx", "deleteMemories(entryKey)"],
    ["components/dictation-dictionary-view.tsx", "removeDictionaryEntry(index)"],
    ["components/model-aliases-section.tsx", "setOpenRow(null)"],
    ["components/cors-origins-section.tsx", "save({ remove: [origin] })"],
    ["components/appearance-custom-controls.tsx", "removeImportedFont(font.name)"],
    ["tabs/browser-tab.tsx", "setDownloadSite(origin, null)"],
    ["tabs/browser-agent-settings.tsx", "setSiteRule(site, null)"],
    ["tabs/computer-use-tab.tsx", "onRemove(app)"],
  ]) {
    const source = readFileSync(settings(path), "utf8").replaceAll(/\s+/g, " ");
    const at = source.indexOf("onceOnDoubleClick(", source.indexOf(" from ") + 6);
    assert.ok(source.slice(source.lastIndexOf("import ")).includes("onceOnDoubleClick("), path);
    assert.ok(at > 0 && source.includes(action), path);
    assert.match(
      source.slice(0, source.indexOf(action) + action.length).slice(-90),
      /onceOnDoubleClick\(/,
      path,
    );
  }
});
