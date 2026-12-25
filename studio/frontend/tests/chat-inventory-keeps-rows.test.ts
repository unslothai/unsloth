// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Each model picker open refreshes both lists. A new array for the same answer rebuilds every picker
// row, but every refresh still reads each local GGUF folder: its files can change while its row does not.

import assert from "node:assert/strict";
import { register, stripTypeScriptTypes } from "node:module";
import test from "node:test";

import {
  mergeChanged,
  readBounded,
} from "../src/components/assistant-ui/composer-model-picker/picker-model.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

installLocalStorageFake();
register("./thread-sampling-resolver.mjs", import.meta.url);

const { useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const state = () => useChatRuntimeStore.getState();

const lora = (id: string, sizeBytes = 1) => ({
  id,
  name: id,
  baseModel: "unsloth/base",
  updatedAt: 1,
  exportType: "gguf" as const,
  sizeBytes,
});
const model = (id: string, isVision = false) => ({
  id,
  name: id,
  isVision,
  isLora: false,
  isGguf: true,
  isMlx: false,
  isAudio: false,
  hasAudioInput: false,
});

test("an unchanged refresh keeps the fine-tune and model lists", () => {
  state().setLoras([lora("a"), lora("b")]);
  state().setModels([model("x"), model("y")]);
  const { loras, models } = state();

  state().setLoras([lora("a"), lora("b")]);
  state().setModels([model("x"), model("y")]);
  assert.equal(state().loras, loras);
  assert.equal(state().models, models);
});

test("a changed refresh is shown, and keeps the rows that did not change", () => {
  state().setLoras([lora("a"), lora("b")]);
  const before = state().loras;
  // Another quant in the folder changes its size, so its quants are read again.
  state().setLoras([lora("a"), lora("b", 2)]);
  assert.notEqual(state().loras, before);
  assert.equal(state().loras[0], before[0]);
  assert.equal(state().loras[1].sizeBytes, 2);

  state().setLoras([lora("b", 2)]);
  assert.deepEqual(state().loras, [lora("b", 2)]);

  state().setModels([model("x")]);
  state().setModels([model("x", true)]);
  assert.equal(state().models[0].isVision, true);
});

test("an empty answer still settles the fine-tune list", () => {
  useChatRuntimeStore.setState({ loras: [], loraInventorySettled: false });
  state().setLoras([]);
  assert.equal(state().loraInventorySettled, true);
});

test("every refresh moves the mark, also when no row changed", () => {
  state().setLoras([lora("a")]);
  const { loras, loraRefresh } = state();
  state().setLoras([lora("a")]);
  assert.equal(state().loras, loras);
  assert.equal(state().loraRefresh, loraRefresh + 1);
});

test("changes that change nothing keep the map and its equal values", () => {
  const a = [{ quant: "Q4" }];
  const prev = new Map([
    ["a", a],
    ["b", [{ quant: "Q8" }]],
  ]);
  assert.equal(mergeChanged(prev, [["a", [{ quant: "Q4" }]], ["c", undefined]]), prev);

  const next = mergeChanged(prev, [
    ["a", [{ quant: "Q4" }]],
    ["b", undefined],
    ["c", []],
  ]);
  assert.deepEqual([...next], [["a", a], ["c", []]]);
  assert.equal(next.get("a"), a);
  assert.equal(prev.size, 2, "the held map is never written to");
});

/** The picker's own loraList and folder reads, run against the real store as its hooks would. */
function mountFolderReads(storeHost = true) {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const lift = (start: string, end: string) => {
    const from = picker.indexOf(start);
    const to = picker.indexOf(end, from);
    assert.ok(from > 0 && to > from, `region ${start} moved`);
    return picker.slice(from, to + end.length);
  };
  const render = new Function(
    "scope",
    `with (scope) {${stripTypeScriptTypes(
      lift("  const lorasFromChatStore = ", "[loraModels, loraRefresh],\n  );") +
        lift("  const quantReads = useRef", "rows, cachedRefresh, loraList]);"),
    )}}`,
  );
  const disk = new Map<string, string[]>();
  const cells: { deps?: unknown[]; value?: unknown; current?: unknown }[] = [];
  let shown: ReadonlyMap<string, unknown> = new Map();
  let partials: ReadonlyMap<string, unknown> = new Map();
  const count = { reads: [] as string[], redraws: 0 };
  let rows: { key: string; kind: string }[] = [];
  let rowsOf: unknown = null;
  const keep = <T,>(prev: T, next: T) => {
    if (next !== prev) count.redraws += 1;
    return next;
  };
  const show = async (open: boolean) => {
    let at = 0;
    const cell = (deps: unknown[], run: () => unknown) => {
      const held = (cells[at++] ??= {});
      if (!held.deps || deps.some((dep, i) => dep !== held.deps?.[i])) {
        held.deps = deps;
        held.value = run();
      }
      return held.value;
    };
    const loraModels = state().loras;
    if (rowsOf !== loraModels) {
      rowsOf = loraModels;
      rows = loraModels.map(({ id }) => ({ key: id, kind: "localGguf" }));
    }
    render({
      open,
      prefetch: false,
      rows,
      loraModels,
      source: { loraModels, lorasFromChatStore: storeHost || undefined },
      cachedRefresh: 1,
      INVENTORY_FRESHNESS_WINDOW_MS: 30_000,
      QUANT_READ_CHUNK: 64,
      QUANT_READ_WORKERS: 6,
      mergeChanged,
      readBounded,
      useChatRuntimeStore: (pick: (s: ReturnType<typeof state>) => unknown) =>
        pick(state()),
      useMemo: (run: () => unknown, deps: unknown[]) => cell(deps, run),
      useEffect: (run: () => unknown, deps: unknown[]) => cell(deps, run),
      useRef: (initial: unknown) => {
        const held = (cells[at++] ??= { current: initial });
        return held;
      },
      quantTarget: (row: { key: string }) => ({ id: row.key }),
      listLocalGgufVariants: async (targets: { id: string }[]) => {
        count.reads.push(...targets.map(({ id }) => id));
        return targets.map(({ id }) => (disk.get(id) ?? []).map((quant) => ({ quant })));
      },
      parseQuants: (_target: unknown, quants: unknown) => ({ quants, partials: [] }),
      rowQuants: async () => null,
      useHfTokenStore: { getState: () => ({ token: "" }) },
      setDiskQuants: (update: (prev: typeof shown) => typeof shown) => {
        shown = keep(shown, update(shown));
      },
      setDevicePartials: (update: (prev: typeof partials) => typeof partials) => {
        partials = keep(partials, update(partials));
      },
    });
    await new Promise((resolve) => setImmediate(resolve));
  };
  /** What a host does: the picker opens, then the refresh lands. */
  const reopen = async () => {
    await show(false);
    await show(true);
    count.reads.length = 0;
    count.redraws = 0;
    state().setLoras(state().loras.map((row) => ({ ...row })));
    await show(true);
  };
  const quants = (key: string) =>
    (shown.get(key) as { quant: string }[]).map(({ quant }) => quant);
  return { disk, show, reopen, count, quants };
}

test("an unchanged refresh reads each folder once and redraws nothing", async () => {
  state().setLoras([lora("a"), lora("b")]);
  const picker = mountFolderReads();
  picker.disk.set("a", ["Q4"]).set("b", ["Q8"]);
  await picker.show(true);
  await picker.reopen();
  assert.deepEqual(picker.count, { reads: ["a", "b"], redraws: 0 });
  await picker.show(true);
  assert.deepEqual(picker.count.reads, ["a", "b"], "one read per refresh");
});

test("a quant added or deleted in a folder whose row did not change shows on the next open", async () => {
  state().setLoras([lora("a"), lora("b")]);
  const picker = mountFolderReads();
  picker.disk.set("a", ["Q4"]).set("b", ["Q8"]);
  await picker.show(true);
  assert.deepEqual(picker.quants("a"), ["Q4"]);

  picker.disk.set("a", ["Q4", "Q6"]);
  await picker.reopen();
  assert.deepEqual(picker.quants("a"), ["Q4", "Q6"]);

  picker.disk.set("a", ["Q6"]);
  await picker.reopen();
  assert.deepEqual(picker.quants("a"), ["Q6"]);
});

test("a host with its own fine-tune list is not read again by the chat store's refresh", async () => {
  state().setLoras([lora("a")]);
  const picker = mountFolderReads(false);
  await picker.show(true);
  await picker.reopen();
  assert.deepEqual(picker.count.reads, []);
});

test("a row is drawn again when only its interrupted downloads change", () => {
  // Its on-disk quants keep their array then, and a Favorites row keeps its wrapper, so nothing else redraws it.
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const deps = /<MemoRow\s+key=\{row\.key\}\s+deps=\{\[([\s\S]*?)\]\}/.exec(picker);
  assert.ok(deps, "the row's deps moved");
  const listed = deps[1].split(",").map((dep) => dep.trim());
  assert.ok(listed.includes("onDisk") && listed.includes("partials"));
});

test("every host that lists the chat store's fine-tunes passes its mark on", () => {
  for (const [file, hosts] of [
    ["features/chat/chat-page.tsx", 2],
    ["features/api-monitor/components/api-model-load-controls.tsx", 1],
    ["features/scheduled-tasks/task-model-picker.tsx", 1],
    ["features/translate/translate-page.tsx", 1],
    ["features/chat/components/side-chat-composer-model-picker.tsx", 1],
  ] as const) {
    const source = readSrc(file);
    assert.equal(source.match(/useMemo<ComposerModelPickerSource>\(/g)?.length, hosts, file);
    assert.equal(source.match(/lorasFromChatStore: true,/g)?.length, hosts, file);
  }
});
