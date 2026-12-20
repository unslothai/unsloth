// SPDX-License-Identifier: AGPL-3.0-only
import test from "node:test";
import assert from "node:assert/strict";
import {
  initial,
  energyStore,
  key,
  liveKey,
  canSplit,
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

test("late start and lost telemetry never dilute complete tokens", () => {
  const b = book(),
    a = sample(t),
    z = sample(t + 3000);
  record(b, p, a, z, "s", [
    { start: t - 30000, end: t + 2000, tokens: 100, done: true },
  ]);
  assert.equal(perThousand(b.generation), null);
  assert.equal(total(b, "Today", "s", t).tokens, 0);
  record(b, p, z, sample(t + 6000), "s", [
    { id: "x", start: t + 4000, end: t + 6000, tokens: 0, done: false },
  ]);
  record(b, p, sample(t + 6000), sample(t + 9000), "s", []);
  assert.equal(perThousand(b.generation), null);
  record(b, p, sample(t + 9000), sample(t + 12000), "s", [
    { start: t + 9100, end: t + 11000, tokens: 20, done: true },
  ]);
  const s = total(b, "Today", "s", t);
  assert.equal(s.tokens, 20);
  assert.equal(s.seconds, 12);
  assert.equal(s.genSeconds, 1.9);
});
test("continuous request across polls commits only once at completion", () => {
  const b = book(),
    req = { id: "r", start: t + 500, end: t + 3000, tokens: 0, done: false };
  record(b, p, sample(t), sample(t + 3000), "s", [req]);
  assert.equal(total(b, "Session", "s", t).genSeconds, 0);
  record(b, p, sample(t + 3000), sample(t + 6000), "s", [
    { ...req, end: t + 5500, tokens: 15, done: true },
  ]);
  const s = total(b, "Session", "s", t);
  assert.equal(s.genSeconds, 5);
  assert.equal(s.tokens, 15);
  assert.ok(perThousand(s));
});
function fixture() {
  const m = new Map<string, string>();
  return {
    m,
    storage: {
      getItem: (k: string) => m.get(k) ?? null,
      setItem: (k: string, v: string) => {
        m.set(k, v);
      },
      removeItem: (k: string) => {
        m.delete(k);
      },
    },
  };
}
test("two windows, restart and interrupted deletion reject a stale day", () => {
  const { m, storage } = fixture(),
    a = energyStore(storage),
    b = energyStore(storage);
  const d = a.checkpoint({ ...a.read(), plan: p });
  b.read();
  record(d.history, p, sample(t), sample(t + 3000), "s", []);
  a.append(d, t);
  const old = m.get(liveKey)!;
  assert.equal(b.read(false).history.last, t + 3000);
  const reset = b.read();
  erase(reset.history, day(t), day(t));
  b.checkpoint(reset);
  m.set(liveKey, old);
  assert.deepEqual(a.read(false).history.days, {});
  assert.deepEqual(energyStore(storage).read().history.days, {});
});
test("reject damaged statistics without overwriting storage and retry quota failure", () => {
  const { m, storage } = fixture(),
    db = energyStore(storage);
  const d = db.read();
  for (const bad of [
    "{",
    JSON.stringify({ ...d, history: { ...d.history, days: { bad: {} } } }),
    JSON.stringify({ ...d, plan: { ...p, rates: [null] } }),
  ]) {
    m.set(key, bad);
    assert.throws(() => db.read());
    assert.equal(m.get(key), bad);
  }
  m.clear();
  const original = storage.setItem;
  storage.setItem = () => {
    throw Error("quota");
  };
  assert.throws(() => db.checkpoint(d));
  storage.setItem = original;
  assert.equal(db.checkpoint(d).revision, 1);
});
test("incremental writes stay bounded over five years and preserve midnight", () => {
  const { m, storage } = fixture(),
    db = energyStore(storage);
  const d = db.read();
  for (let i = 1825; i > 0; i--) {
    const at = t - i * 86400000;
    record(d.history, p, sample(at), sample(at + 3000), "s", []);
  }
  const before = db.checkpoint(d),
    base = m.get(key);
  record(before.history, p, sample(t), sample(t + 3000), "s", []);
  db.append(before, t);
  assert.ok(m.get(liveKey)!.length < 2048);
  assert.equal(m.get(key), base);
  assert.equal(Object.keys(db.read().history.days).length, 1826);
  const midnight = new Date(2026, 1, 2).getTime(),
    next = db.read();
  record(
    next.history,
    p,
    sample(midnight - 1000),
    sample(midnight + 1000),
    "s",
    [],
  );
  db.append(next, midnight - 1000);
  assert.equal(db.read().history.days[day(midnight)].sum.seconds, 1);
});
test("invalid draft time cannot be split", () => {
  assert.equal(
    canSplit({ ...p, slots: [{ zone: 0, start: "bad" }] }, 0),
    false,
  );
});

test("adjacent completed windows do not double count, unpriced tokens stay visible", () => {
  const b = book();
  for (let i = 0; i < 3; i++) {
    const start = t + i * 3000;
    record(b, i === 0 ? initial : p, sample(start), sample(start + 3000), "s", [
      { start, end: start + 3000, tokens: 10, done: true },
    ]);
  }
  const s = total(b, "Today", "s", t);
  assert.equal(s.tokens, 30);
  assert.equal(s.pricedTokens, 20);
  assert.equal(s.genSeconds, 6);
  assert.equal(perThousand(s), s.genCost * 50);
});
test("a stale writer cannot resurrect deleted days", () => {
  const { storage } = fixture(),
    a = energyStore(storage),
    b = energyStore(storage);
  const d = a.checkpoint(a.read());
  b.checkpoint(b.read());
  assert.throws(() => a.append(d, t), /revision/);
});
test("midnight during suspension preserves the previous delta", () => {
  const { storage } = fixture(),
    db = energyStore(storage);
  const d = db.checkpoint(db.read());
  record(d.history, p, sample(t), sample(t + 3000), "s", []);
  db.append(d, t);
  const next = db.read(),
    later = t + 86400000;
  record(next.history, p, sample(later), sample(later + 3000), "s", []);
  db.append(next, later);
  assert.equal(
    total(energyStore(storage).read().history, "All time", "s", later).seconds,
    6,
  );
});

test("partial request after a telemetry outage is excluded even with reported tokens", () => {
  const b = book();
  record(b, p, sample(t), sample(t + 3000), "s", [
    { start: t + 1, end: t + 2000, done: true, partial: true, tokens: 10 },
  ]);
  assert.equal(perThousand(b.generation), null);
  assert.equal(total(b, "Today", "s", t).genSeconds, 0);
  assert.ok(total(b, "Today", "s", t).cost > 0);
});
