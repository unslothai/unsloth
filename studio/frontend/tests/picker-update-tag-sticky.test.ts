// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  applyPickerUpdates,
  createPickerUpdates,
  pickerRowUpdates,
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
