// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createPickerUpdates } from "../src/components/assistant-ui/composer-model-picker/picker-updates.ts";
import {
  bumpGgufVariantsCacheVersion,
  subscribeGgufVariantsCache,
} from "../src/features/hub/inventory/gguf-variants-cache-events.ts";

const repo = "Org/Model";
const key = "gguf:org/model";
const other = "Org/Other";
const otherKey = "gguf:org/other";
const update = { quant: "Q8_0", downloaded: true, update_available: true };
const hour = 60 * 60 * 1000;

function fixture(seed: object = {}, initialTime = 1000) {
  let time = initialTime;
  let raw = JSON.stringify(seed);
  const storage = {
    getItem: () => raw,
    setItem: (_key: string, value: string) => {
      raw = value;
    },
  };
  return {
    store: createPickerUpdates(storage, () => time),
    advance: (ms: number) => {
      time += ms;
    },
    persisted: () => JSON.parse(raw),
  };
}

test("background scanners share a cooldown and release the queue on failure", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { store } = fixture();
  const flush = () => new Promise<void>((resolve) => setImmediate(resolve));
  const started: string[] = [];
  let reject!: (error: Error) => void;
  const pending = new Promise<never>((_resolve, fail) => { reject = fail; });
  const first = store.readSerial(() => {
    started.push(repo);
    return pending;
  }, true);
  const second = store.readSerial(async () => { started.push(other); }, true);
  const expanded = store.readSerial(async () => { started.push("expanded"); });
  await flush();
  assert.deepEqual(started, [repo]);
  t.mock.timers.tick(1500);
  reject(new Error("Hub unavailable"));
  await assert.rejects(first, /Hub unavailable/);
  await flush();
  assert.deepEqual(started, [repo, "expanded"]);
  await expanded;
  t.mock.timers.tick(1499);
  await flush();
  assert.deepEqual(started, [repo, "expanded"]);
  t.mock.timers.tick(1);
  await second;
  assert.deepEqual(started, [repo, "expanded", other]);
});

test("an empty fresh answer replaces the tags and starts a new six-hour window", () => {
  const { store, advance, persisted } = fixture();
  store.record(repo, [update], store.generation(repo));
  advance(6 * hour);
  store.beginScan(repo)?.();
  store.record(repo, [], store.generation(repo));
  assert.deepEqual(persisted()[key], { at: 1000 + 6 * hour, quants: [] });
  assert.equal(store.fresh(repo), true);
  advance(6 * hour);
  assert.ok(store.beginScan(repo));
});

test("forget rejects answers requested before the quant started updating", () => {
  const { store, advance, persisted } = fixture();
  store.record(repo, [update], store.generation(repo));
  advance(6 * hour);
  const oldGeneration = store.generation(repo);
  const finish = store.beginScan(repo);
  assert.ok(finish);
  store.forget(repo, update.quant);
  finish([update]);
  store.record(repo, [update], oldGeneration);
  assert.equal(store.getSnapshot().answers.get(key)?.quants.size, 0);
  assert.deepEqual(persisted()[key].quants, []);
  assert.ok(store.beginScan(repo));
});

test("a cache event invalidates only the changed repo and rejects its pending answer", (t) => {
  const { store, advance, persisted } = fixture();
  t.after(subscribeGgufVariantsCache(store.invalidate));
  store.record(repo, [update], store.generation(repo));
  store.record(other, [update], store.generation(other));
  advance(6 * hour);
  store.beginScan(repo)?.();
  assert.equal(store.beginScan(repo.toLowerCase()), undefined);
  bumpGgufVariantsCacheVersion(repo);
  const finish = store.beginScan(repo);
  assert.ok(finish);
  const version = store.getSnapshot().scanVersion;
  bumpGgufVariantsCacheVersion("ORG/MODEL");
  assert.equal(store.getSnapshot().scanVersion, version + 1);
  assert.equal(store.getSnapshot().answers.has(otherKey), true);
  assert.equal(persisted()[key], undefined);
  finish([update]);
  assert.equal(store.getSnapshot().answers.has(key), false);
  assert.equal(store.getSnapshot().scanVersion, version + 2);
  assert.ok(store.beginScan(repo));
});

test("a global cache event drops all answers, including pending reads for a different repo", (t) => {
  const { store, persisted } = fixture();
  t.after(subscribeGgufVariantsCache(store.invalidate));
  store.record(repo, [update], store.generation(repo));
  const finish = store.beginScan(other);
  assert.ok(finish);
  bumpGgufVariantsCacheVersion();
  finish([update]);
  assert.equal(store.getSnapshot().answers.size, 0);
  assert.deepEqual(persisted(), {});
});

test("persisted answers expire after a day when the store loads", () => {
  const { store } = fixture(
    {
      [key]: { at: hour, quants: ["q8_0"] },
      [otherKey]: { at: 2 * hour, quants: ["q4_k_m"] },
    },
    25 * hour,
  );
  assert.deepEqual([...store.getSnapshot().answers.keys()], [otherKey]);
});

test("persistence keeps at most 100 answers while the session retains freshness", () => {
  const { store, persisted } = fixture();
  for (let i = 0; i <= 100; i++) {
    const id = `org/repo-${i}`;
    store.record(id, [update], store.generation(id));
  }
  assert.equal(store.fresh("org/repo-0"), true);
  store.record("org/repo-0", [{ ...update, quant: "Q4_K_M" }], store.generation("org/repo-0"));
  const saved = persisted();
  assert.equal(Object.keys(saved).length, 100);
  assert.equal(saved["gguf:org/repo-1"], undefined);
  assert.deepEqual(saved["gguf:org/repo-0"].quants, ["q4_k_m"]);
});
