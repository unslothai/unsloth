// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type ComposerModelPickerSource,
  sameSourceForRows,
} from "../src/components/assistant-ui/composer-model-picker/context.ts";
import { withRows } from "../src/components/assistant-ui/composer-model-picker/built-portions.ts";
import { type Props, jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const named = (own: object = {}) =>
  new Proxy(own, { get: (from, name) => (name in from ? Reflect.get(from, name) : String(name)) });
const load = (path: string, stubs: Record<string, unknown>) =>
  loadWithStubs<Record<string, (props: Props) => unknown>>(
    new URL(`../src/features/model-picker/components/model-selector/${path}`, import.meta.url),
    new Proxy({ react, "react/jsx-runtime": jsxRuntime, ...stubs } as Record<string, unknown>, {
      has: () => true,
      get: (from, name) => (name in from ? from[String(name)] : named()),
    }),
  );

test("opening and closing the picker leaves its rows as they are", () => {
  const noop = () => undefined;
  const source = {
    models: [],
    loraModels: [],
    externalModels: [],
    externalConnections: [],
    onPick: noop,
    eject: noop,
    ejectAll: noop,
    open: false,
    onOpenChange: noop,
    configRequest: null,
    onConfigRequestAdopted: noop,
    onFoldersChange: noop,
    onModelsChange: noop,
    deleteDisabled: false,
    activeModelConfig: null,
    loadedContextLength: null,
    loaded: false,
  } satisfies ComposerModelPickerSource;
  assert.equal(sameSourceForRows(source, { ...source, open: true }), true);
  assert.equal(sameSourceForRows(source, { ...source, loadedContextLength: 4096 }), true);
  for (const change of [
    { deleteDisabled: true },
    { downloadsDisabled: true },
    { loaded: true },
    { models: [] },
    { onPick: () => undefined },
    { onOpenChange: () => undefined },
    { onModelsChange: () => undefined },
    { selection: { id: "a", ggufVariant: null } },
  ]) {
    assert.equal(sameSourceForRows(source, { ...source, ...change }), false, JSON.stringify(change));
  }
  assert.equal(sameSourceForRows(null, null), true);
  assert.equal(sameSourceForRows(null, source), false);
});

test("a row builds its delete and update dialogs on their first use and keeps them to fade out", async () => {
  const { ModelRowMenu } = load("model-row-menu.tsx", {
    "@/features/hub": named({
      useDeleteImpact: () => null,
      useLocalDeletePlan: () => ({}),
      deleteConfirmGate: () => ({}),
      listedDependents: () => [],
      subscribeJobListeners: () => () => undefined,
    }),
    "@/features/library": { useRevealLabel: () => null },
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/utils": { cn: () => "" },
    "../../model-config/remembered-run-settings": { useHasRememberedRunSettings: () => false },
  });
  const row = open(ModelRowMenu, () => ({
    ariaLabel: "More",
    del: { title: "Delete?", description: "", successMessage: "", onConfirm: () => undefined },
    update: { title: "Update?", description: "", repoId: "a", onConfirm: () => undefined },
  }));
  await row.settle();
  const dialogs = () =>
    ["DeleteConfirmDialog", "UpdateConfirmDialog"].map((name) => row.find(name).map((d) => d.props.open));
  assert.deepEqual(dialogs(), [[], []]);
  const [update, del] = row.find("DropdownMenuItem");
  del.props.onSelect({ stopPropagation: () => undefined });
  await row.settle();
  assert.deepEqual(dialogs(), [[true], []]);
  row.find("DeleteConfirmDialog")[0].props.onOpenChange(false);
  await row.settle();
  assert.deepEqual(dialogs(), [[false], []]);
  update.props.onSelect({ stopPropagation: () => undefined });
  await row.settle();
  assert.deepEqual(dialogs(), [[false], [true]]);
  row.close();
});

test("letters typed in the search field reach the list only once typing pauses", async () => {
  let debounced = "";
  const { PickerSearchInput } = load("picker-search-input.tsx", {
    "@/hooks": { useDebouncedValue: () => debounced },
  });
  const searched: string[] = [];
  const onSearch = (query: string) => void searched.push(query);
  const field = open(PickerSearchInput, () => ({ onSearch, placeholder: "Search" }));
  await field.settle();
  for (const value of ["q", "qw", "qwen"]) {
    field.find("Input")[0].props.onChange({ target: { value } });
    await field.settle();
    assert.equal(field.find("Input")[0].props.value, value);
  }
  assert.deepEqual(searched, [""]);
  debounced = "qwen";
  await field.settle();
  assert.deepEqual(searched, ["", "qwen"]);
  field.close();
});

test("rows get their buttons in portions around what is in sight", () => {
  const has = (from: number, to: number, rows: number, built: number[] = []) =>
    [...withRows(new Set(built), from, to, rows)].sort((a, b) => a - b);
  assert.deepEqual(has(0, 12, 300), [0]);
  assert.deepEqual(has(0, 30, 300), [0, 1]);
  assert.deepEqual(has(290, 299, 300, [0]), [0, 6, 7]);
  assert.deepEqual(has(100, 110, 300), [2, 3]);
  assert.deepEqual(has(0, 5, 3), [0]);
  assert.deepEqual(has(0, 0, 0), []);
  const built = new Set([0, 1]);
  assert.equal(withRows(built, 5, 15, 300), built);
});
