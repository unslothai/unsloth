// SPDX-License-Identifier: AGPL-3.0-only
import test from "node:test";
import assert from "node:assert/strict";
import {
  initial,
  addZone,
  removeZone,
  splitSlot,
  preset,
  price,
  valid,
  book,
  record,
  total,
  day,
  erase,
  watts,
  perThousand,
} from "../src/features/monitor/electricity.ts";
const p = {
  ...initial,
  mode: "both" as const,
  rates: ["2", "6", "9,5"],
  slots: preset(3),
};
const t = new Date(2026, 1, 1, 7, 0, 0).getTime();
const sample = (at: number) => ({ t: at, cpu: 100, gpu: 200 });
test("daily presets use half-open local time intervals and repeated zones", () => {
  assert.ok(valid(p));
  assert.equal(price(p, t - 1), 2);
  assert.equal(price(p, t), 9.5);
  assert.equal(price(p, t + 3 * 3600000), 6);
  assert.equal(price(p, t + 10 * 3600000), 9.5);
  assert.equal(price(initial, t), null);
  assert.equal(price({ ...initial, rates: ["0"] }, t), 0);
});
test("custom zones, split and remove", () => {
  let q = initial;
  for (let i = 0; i < 15; i++) q = addZone(q);
  assert.ok(valid(q));
  assert.equal(q.rates.length, 16);
  q = { ...q, slots: splitSlot(q, 0, 3) };
  assert.ok(valid(q));
  assert.ok(valid(removeZone(q, 3)));
});
test("reject overlaps, invalid times, gaps, negative prices and bad efficiency", () => {
  for (const start of ["", "00:00", "24:00", "12:60", "19:30"])
    assert.ok(
      !valid({
        ...p,
        slots: p.slots.map((s, i) => (i === 1 ? { ...s, start } : s)),
      }),
    );
  assert.ok(!valid({ ...p, slots: p.slots.slice(1) }));
  assert.ok(!valid({ ...initial, rates: ["-1"] }));
  assert.ok(!valid({ ...p, efficiency: 0 }));
});
test("meter modes, missing sensor and wall estimate", () => {
  const a = sample(t);
  assert.equal(watts({ ...p, mode: "cpu" }, a), 100);
  assert.equal(watts({ ...p, mode: "gpu" }, a), 200);
  assert.equal(watts(p, { ...a, gpu: null }), null);
  assert.equal(watts({ ...p, extra: 60, efficiency: 90 }, a), 400);
});
test("split a sample across rates and count overlapping generation only once", () => {
  const b = book();
  record(b, p, sample(t - 6000), sample(t + 6000), "s", [
    { start: t - 3000, end: t + 3000, tokens: 50, done: true },
    { start: t, end: t + 3000, tokens: 50, done: true },
  ]);
  const s = total(b, "Today", "s", t);
  assert.equal(s.kwh, 0.001);
  assert.ok(Math.abs(s.cost - 0.00575) < 1e-10);
  assert.equal(s.tokens, 100);
  assert.equal(s.genSeconds, 6);
  assert.ok(Math.abs((perThousand(s) ?? 0) - 0.02875) < 1e-10);
  assert.equal(b.generation.seconds, 6);
});
test("midnight, month and inclusive deletion survive JSON persistence", () => {
  const b = book(),
    m = new Date(2026, 1, 1).getTime();
  record(b, p, sample(m - 3000), sample(m + 3000), "a", []);
  const restored = JSON.parse(JSON.stringify(b));
  assert.equal(total(restored, "Month", "a", m).seconds, 3);
  assert.equal(total(b, "Session", "b", m).seconds, 0);
  erase(restored, day(m), day(m));
  assert.equal(total(restored, "All time", "a", m).seconds, 3);
  assert.throws(() => erase(b, "2026-02-02", "2026-02-01"));
});
test("ignore long, duplicated and reverse intervals and preserve unknown prices", () => {
  const b = book();
  record(b, p, sample(t), sample(t + 20000), "s", []);
  record(b, p, sample(t), sample(t - 1000), "s", []);
  record(b, initial, sample(t), sample(t + 3000), "s", []);
  record(b, p, sample(t), sample(t + 3000), "s", []);
  const s = total(b, "All time", "s", t);
  assert.equal(s.seconds, 3);
  assert.equal(s.unpriced, s.kwh);
  assert.equal(perThousand(s), null);
});

test("changing rates never reprices earlier samples or changes energy", () => {
  const b = book();
  const a = { ...p, rates: ["1", "1", "1"] };
  record(b, a, sample(t), sample(t + 12000), "session", []);
  record(
    b,
    { ...p, rates: ["4", "4", "4"] },
    sample(t + 12000),
    sample(t + 24000),
    "session",
    [],
  );
  assert.equal(total(b, "Session", "session", t).kwh, 0.002);
  assert.equal(total(b, "Session", "session", t).cost, 0.005);
});
test("history reset clears the latest generation but preserves other days", () => {
  const b = book();
  const tomorrow = t + 86400000;
  record(b, p, sample(t), sample(t + 3000), "s", []);
  record(b, p, sample(tomorrow), sample(tomorrow + 3000), "s", [
    { start: tomorrow, end: tomorrow + 3000, tokens: 8, done: true },
  ]);
  assert.equal(b.generation.tokens, 8);
  erase(b, day(tomorrow), day(tomorrow));
  assert.equal(b.generation.tokens, 0);
  assert.equal(total(b, "All time", "s", t).seconds, 3);
  erase(b, "0000-01-01", "9999-12-31");
  assert.deepEqual(b.days, {});
});
test("missing meter data does not turn a generation into a free one", () => {
  const b = book();
  record(b, p, sample(t), { ...sample(t + 3000), gpu: null }, "s", [
    { start: t, end: t + 3000, tokens: 8, done: true },
  ]);
  assert.equal(b.generation.missing, 3);
  assert.equal(perThousand(b.generation), null);
});
