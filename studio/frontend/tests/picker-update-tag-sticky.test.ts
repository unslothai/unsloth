// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  WHOLE_CHECKPOINT,
  applyPickerUpdates,
  createPickerUpdates,
  pickerRowUpdates,
  rowsWithUpdates,
  storedUpdates,
} from "../src/components/assistant-ui/composer-model-picker/picker-updates.ts";

const repo = "Org/Model";
const key = "gguf:org/model";
const q4 = { quant: "Q4_K_M", downloaded: true, update_available: false };
const q8 = { quant: "Q8_0", downloaded: true, update_available: false };

test("both picker views apply a single scan result and clear a started quant immediately", () => {
  let persisted = "";
  let reads = 0;
  const store = createPickerUpdates({
    getItem: () => {
      reads++;
      return persisted;
    },
    setItem: (_key, value) => {
      persisted = value;
    },
  });
  const disk = [q4, q8];
  const tags = () =>
    applyPickerUpdates(disk, store.getSnapshot().answers.get(key))
      .filter((variant) => variant.update_available)
      .map((variant) => variant.quant);
  const left: string[][] = [];
  const right: string[][] = [];
  const stopLeft = store.subscribe(() => left.push(tags()));
  store.subscribe(() => right.push(tags()));
  const finish = store.beginScan(repo);
  assert.ok(finish);
  assert.equal(store.beginScan(repo.toLowerCase()), undefined);
  finish([
    { ...q4, update_available: true },
    { ...q8, update_available: true },
  ]);
  assert.deepEqual(left, [["Q4_K_M", "Q8_0"]]);
  assert.deepEqual(right, left);
  assert.equal(store.beginScan(repo), undefined);
  assert.equal(reads, 1);

  stopLeft();
  store.forget("ORG/MODEL", "q8_0");
  assert.deepEqual(right, [["Q4_K_M", "Q8_0"], ["Q4_K_M"]]);
  assert.equal(left.length, 1);
  assert.deepEqual(JSON.parse(persisted)[key].quants, ["q4_k_m"]);
  const openOffer = [{ ...q8, update_available: true }];
  assert.equal(
    applyPickerUpdates(openOffer, store.getSnapshot().answers.get(key))[0].update_available,
    false,
  );
});

test("a pinned row shows only its own quant's update", () => {
  const variants = [{ ...q4, update_available: true }, q8];
  assert.deepEqual(pickerRowUpdates(variants, q8), []);
  assert.deepEqual(pickerRowUpdates(variants, null), []);
  const updatedQ8 = { ...q8, update_available: true };
  assert.deepEqual(pickerRowUpdates([variants[0], updatedQ8], updatedQ8), [
    updatedQ8,
  ]);
});

test("a whole checkpoint's answer survives a reload and clears once its update starts", () => {
  let persisted = "";
  const storage = {
    getItem: () => persisted,
    setItem: (_key: string, value: string) => void (persisted = value),
  };
  const whole = {
    quant: WHOLE_CHECKPOINT,
    downloaded: true,
    update_available: true,
  };
  const store = createPickerUpdates(storage);
  store.beginScan(repo)?.([whole]);
  const reloaded = createPickerUpdates(storage).getSnapshot().answers;
  assert.deepEqual(storedUpdates(reloaded.get(key), 42), [
    { ...whole, filename: "", size_bytes: 42 },
  ]);
  store.forget(repo, WHOLE_CHECKPOINT);
  assert.deepEqual(storedUpdates(store.getSnapshot().answers.get(key)), []);
});

test("a folder listing leaves the root weights' verdict, age and failed check to the root check", () => {
  let clock = 1e9;
  const store = createPickerUpdates({ getItem: () => null, setItem: () => undefined }, () => clock);
  const [root, folder] = [WHOLE_CHECKPOINT, "4-bit"].map((quant) => ({ quant, downloaded: true, update_available: true }));
  const quants = () => [...(store.getSnapshot().answers.get(key)?.quants ?? [])].sort();
  const list = () => store.record(repo, [folder], store.generation(repo), true);
  store.record(repo, [root], store.generation(repo));
  clock += 7 * 60 * 60 * 1000;
  list();
  assert.deepEqual([quants(), store.canScan(repo)], [[WHOLE_CHECKPOINT, "4-bit"], true]);
  (store.beginScan(repo) ?? assert.fail("due"))([folder], true); // root check failed: no retry this session
  list();
  assert.deepEqual([quants(), store.canScan(repo)], [[WHOLE_CHECKPOINT, "4-bit"], false]);
  store.record(repo, [folder, { ...root, update_available: false }], store.generation(repo));
  assert.deepEqual(quants(), ["4-bit"]);
});

test("the updates filter keeps tagged rows in order and drops one once its update starts", () => {
  const store = createPickerUpdates({ getItem: () => null, setItem: () => undefined });
  const rows = [
    { id: "Org/Two-Quants" },
    { id: "Org/Current" },
    { id: "Org/Partial", partial: true },
    { id: "Org/Unchecked" },
    { id: "Org/One-Quant" },
  ];
  const disk = new Map([
    ["Org/Two-Quants", [q4, q8]],
    ["Org/Current", [q4]],
    ["Org/Partial", [q4]],
    ["Org/Unchecked", [q4]],
    ["Org/One-Quant", [q8]],
  ]);
  const listed = () =>
    rowsWithUpdates(rows, (row) =>
      applyPickerUpdates(
        disk.get(row.id) ?? [],
        store.getSnapshot().answers.get(`gguf:${row.id.toLowerCase()}`),
      ),
    ).map((row) => row.id);
  const scan = (id: string, stale: string[]) =>
    store.beginScan(id)?.(
      (disk.get(id) ?? []).map((v) => ({ ...v, update_available: stale.includes(v.quant) })),
    );

  assert.deepEqual(listed(), []);
  scan("Org/One-Quant", ["Q8_0"]);
  assert.deepEqual(listed(), ["Org/One-Quant"]);
  scan("Org/Two-Quants", ["Q4_K_M", "Q8_0"]);
  scan("Org/Current", []);
  scan("Org/Partial", ["Q4_K_M"]);
  assert.deepEqual(listed(), ["Org/Two-Quants", "Org/One-Quant"]);

  store.forget("Org/One-Quant", "Q8_0");
  store.forget("Org/Two-Quants", "Q4_K_M");
  assert.deepEqual(listed(), ["Org/Two-Quants"]);
  store.forget("Org/Two-Quants", "Q8_0");
  assert.deepEqual(listed(), []);
});

test("the updates filter lists a whole MLX checkpoint by its stored answer", () => {
  const store = createPickerUpdates({ getItem: () => null, setItem: () => undefined });
  const rows: { id: string; partial?: boolean }[] = [{ id: repo }, { id: "Org/Other" }];
  const listed = () =>
    rowsWithUpdates(rows, (row) =>
      storedUpdates(store.getSnapshot().answers.get(`gguf:${row.id.toLowerCase()}`)),
    );
  store.beginScan(repo)?.([{ quant: WHOLE_CHECKPOINT, downloaded: true, update_available: true }]);
  assert.deepEqual(listed(), [{ id: repo }]);
  store.forget(repo, WHOLE_CHECKPOINT);
  assert.deepEqual(listed(), []);
});
