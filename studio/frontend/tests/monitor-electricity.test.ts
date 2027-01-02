// SPDX-License-Identifier: AGPL-3.0-only
import test from "node:test";
import assert from "node:assert/strict";
import { nextDelay, samplerLifecycle, snapshotFull, energyStore, key, liveKey, record, erase } from "../src/features/monitor/energy-legacy.ts";
import {
  initial,
  meterKey,
  canSplit,
  addZone,
  removeZone,
  splitSlot,
  preset,
  price,
  valid,
  book,
  empty,
  total,
  day,
  watts,
  perThousand,
  report,
  sensorEnergy,
} from "../src/features/monitor/electricity.ts";
test("the latest generation never reuses a previous group's price during warm-up", () => {
  const prior = { ...book().generation, cost: 0.1, genSeconds: 2, genCost: 0.1, tokens: 10 };
  const warming = report(prior, "Generation", true, false);
  assert.equal(warming.sum.tokens, 0);
  assert.equal(warming.sum.cost, 0);
  assert.equal(warming.genCost, null);
  assert.equal(warming.tokenPrice, null);
  const pending = report(prior, "Generation", false, true);
  assert.equal(pending.sum.tokens, 10);
  assert.equal(pending.genCost, null);
  assert.equal(pending.tokenPrice, null);
  for (const ready of [report(prior, "Generation", false), report(prior, "Session", true, true)]) {
    assert.equal(ready.genCost, 0.1);
    assert.equal(ready.tokenPrice, 10);
  }
  assert.equal(report({ ...prior, incomplete: true }, "Generation", false).genCost, null);
  assert.equal(report({ ...prior, genCost: 0 }, "Generation", false).genCost, 0);
});

test("zero consumption differs from a sensor missing outside the selected meter", () => {
  const zero = { ...book().generation, seconds: 3, meter: "gpu/0/100" };
  assert.equal(sensorEnergy(zero, "cpu"), null);
  assert.equal(sensorEnergy(zero, "gpu"), 0);
  assert.equal(sensorEnergy({ ...zero, meter: "both/10/85" }, "cpu"), 0);
  assert.equal(sensorEnergy({ ...zero, meter: "cpu/10/85" }, "gpu"), null);
  assert.equal(sensorEnergy({ ...zero, cpu: 0.05 }, "cpu"), 0.05);
  assert.equal(sensorEnergy({ ...zero, seconds: 0 }, "gpu"), null);
});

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
    JSON.stringify({ ...d, history: { ...d.history, generation: { ...empty(), tokens: 1.5 } } }),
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

test("a long gap closes the pending group and reports uncovered time immediately", () => {
  const b = book();
  record(b, p, sample(t), sample(t+3000), "s", [
    {id:"x", start:t, end:t+3000, done:false, tokens:0},
  ]);
  record(b, p, sample(t+3000), sample(t+22000), "s", []);
  assert.equal(b.pending, false);
  assert.equal(b.generation.incomplete, true);
  assert.equal(total(b,"Today","s",t).missing, 19);
  assert.equal(total(b,"Today","s",t).seconds, 3);
});

test("bounded server history and late reads never invent a token price", () => {
  const recent = Array.from({length: 50}, () => ({status: "completed", finished_at: 12}));
  assert.equal(snapshotFull(recent, 11000), true);
  assert.equal(snapshotFull(recent.slice(1), 11000), false);
  assert.equal(snapshotFull(recent, 12000), false);
  assert.equal(snapshotFull([...recent.slice(1), {status:"running",finished_at:12}],11000), false);
  const h = book();
  record(h,p,sample(t),sample(t+3000),"s",[
    {id:"a",start:t,end:t+2500,tokens:300,done:true,partial:true}
  ],true);
  assert.equal(perThousand(h.generation),null);
  assert.equal(total(h,"Today","s",t).partialTokens,true);
  assert.ok(h.days[day(t)].sum.cost>0);
  assert.equal(nextDelay(500), 2500);
  assert.equal(nextDelay(5000), 100);
});

test("cached totals survive meter changes, midnight, reload and deletion", () => {
  const {storage} = fixture(), db = energyStore(storage);
  let d = db.checkpoint(db.read());
  for (const i of [0,1,2,3]) {
    const at = t + (i < 2 ? 0 : 86400000) + (i%2)*3000;
    d = db.read(false);
    const plan = i ? {...p,extra:50} : p;
    record(d.history,plan,sample(at),sample(at+3000),"s",[]);
    d = db.append(d,at);
    for (const period of ["Today","Session","Month","All time"]) {
      const current = total(d.history,period,"s",at);
      assert.deepEqual(current,total(structuredClone(d.history),period,"s",at));
      assert.ok(current.seconds>0);
    }
    assert.equal(total(d.history,"All time","s",at).meter, i ? "*" : meterKey(p));
  }
  erase(d.history,day(t),day(t));
  db.checkpoint(d);
  assert.equal(total(energyStore(storage).read().history,"All time","s",t).seconds,6);
});

test("a frozen or cached page hands leadership to another tab exactly once", () => {
  const tabs = [new EventTarget(), new EventTarget()];
  const queue = new Set<number>();
  const stops = tabs.map((tab, i) => samplerLifecycle(tab, tab, () => {
    assert.equal(queue.has(i), false);
    queue.add(i);
    return () => { assert.ok(queue.delete(i)); };
  }));
  assert.deepEqual([...queue], [0,1]);
  tabs[0].dispatchEvent(new Event("freeze"));
  tabs[0].dispatchEvent(new Event("pagehide"));
  assert.deepEqual([...queue], [1]);
  tabs[0].dispatchEvent(new Event("resume"));
  tabs[0].dispatchEvent(new Event("pageshow"));
  assert.deepEqual([...queue], [1,0]);
  stops.forEach(stop => stop());
  tabs[1].dispatchEvent(new Event("resume"));
  assert.equal(queue.size, 0);
});

test("a gap crossing midnight is attributed to the correct dates", () => {
  const midnight = new Date(2026,1,2).getTime(), b = book();
  record(b,p,sample(midnight-8000),sample(midnight-5000),"s",[]);
  record(b,p,sample(midnight-5000),sample(midnight+17000),"s",[]);
  assert.equal(total(b,"Today","s",midnight-1).missing,5);
  assert.equal(total(b,"Today","s",midnight).missing,17);
  assert.equal(total(b,"All time","s",midnight).seconds,3);
});

test("a clock correction starts a new epoch without dropping subsequent readings", () => {
  const h = book();
  record(h,p,sample(t),sample(t+3000),"s",[]);
  const a = t-3600000;
  record(h,p,{...sample(t+3000),mono:3000},{...sample(a),mono:6000},"s",[]);
  for(let i=0;i<100;i++)
    record(h,p,sample(a+i*3000),sample(a+(i+1)*3000),"s",[]);
  assert.equal(total(h,"Today","s",t).seconds,303);
  assert.equal(total(h,"Today","s",t).missing,3);
});

test("measured time, not wall-clock drift, determines the energy", () => {
  const h = book();
  record(h,p,{...sample(t),mono:0},{...sample(t+3200),mono:3000},"s",[]);
  assert.equal(total(h,"Today","s",t).seconds,3);
  assert.equal(total(h,"Today","s",t).kwh,0.00025);
});

test("a partial parallel request invalidates just its connected group", () => {
  const h = book();
  record(h,p,sample(t),sample(t+3000),"s",[
    {id:"a",start:t,end:t+2000,tokens:50,done:true},
    {id:"b",start:t+100,end:t+500,tokens:0,done:true,partial:true},
  ]);
  assert.equal(perThousand(h.generation),null);
  assert.equal(perThousand(total(h,"Today","s",t)),null);
  assert.equal(total(h,"Today","s",t).seconds,3);
});

test("a thousand simultaneous completions share energy once", () => {
  const h = book();
  record(h,p,sample(t),sample(t+3000),"s",Array.from({length:1000},(_,i)=>({
    id:String(i),start:t,end:t+3000,tokens:10,done:true,
  })));
  const sum=total(h,"Today","s",t);
  assert.equal(sum.tokens,10000);
  assert.equal(sum.genSeconds,3);
  assert.ok(Math.abs(perThousand(sum)!-0.0002375)<1e-12);
});

test("the open-day path shares the archive and deletion cannot restore it", () => {
  for (const days of [365, 1825]) {
    const {storage,m} = fixture(), db = energyStore(storage);
    const d = db.read();
    for(let i=days;i>0;i--) {
      const start=t-i*86400000;
      record(d.history,p,sample(start),sample(start+3000),"s",[]);
    }
    const saved=db.checkpoint(d);
    const baseline=m.get(key);
    record(saved.history,p,sample(t),sample(t+3000),"s",[]);
    db.append(saved,t);
    const hot=db.read(false,day(t));
    assert.equal(Object.keys(hot.history.days).length,1);
    assert.equal(total(hot.history,"All time","s",t).seconds,3*(days+1));
    assert.equal(m.get(key),baseline);
    const current=db.read();
    erase(current.history,"2000-01-01",day(t));
    db.checkpoint(current);
    assert.throws(()=>db.append(hot,t),/revision/);
    assert.equal(total(db.read().history,"All time","s",t).seconds,0);
  }
});

test("time mask keeps the separator, caret and validation in sync", async () => {
  const { maskTime } = await import("../src/features/monitor/electricity.ts");
  assert.equal(typeof maskTime, "function");
  assert.deepEqual(maskTime("0700",4),{value:"07:00",caret:5});
  assert.deepEqual(maskTime("153",3),{value:"15:3",caret:4});
  assert.deepEqual(maskTime("7:00",4),{value:"07:00",caret:5});
  assert.equal(maskTime("730",3,true).value,"07:30");
  assert.equal(maskTime("07:0",4,true).value,"07:0");
  assert.equal(maskTime("23:59",5).value,"23:59");
  assert.equal(maskTime("x07a00",6).value,"07:00");
  assert.equal(maskTime("",0).value,"");
  assert.equal(maskTime("12:45",1).caret,1);
  assert.equal(maskTime("15:30",4).caret,4);
  for(const raw of ["24:00","1260","28:11","07:","25:80"]){
    const time=maskTime(raw,raw.length).value;
    assert.equal(valid({...initial,slots:[...initial.slots,{start:time,zone:0}]}),false);
  }
});

test("unordered tariffs across midnight cover the day exactly once", async () => {
  const {parseRanges, formatRanges} = await import("../src/features/monitor/electricity.ts");
  assert.equal(typeof parseRanges,"function");
  const parsed = parseRanges(["17.00-21.00; 7.00-10.00","23.00-7.00","10.00-17.00; 21.00-23.00"]);
  assert.deepEqual(parsed.slots,[
    {start:"00:00",zone:1},{start:"07:00",zone:0},{start:"10:00",zone:2},
    {start:"17:00",zone:0},{start:"21:00",zone:2},{start:"23:00",zone:1},
  ]);
  assert.deepEqual(parseRanges(formatRanges(parsed.slots!,3)).slots,parsed.slots);
  assert.equal(parseRanges(["00:00–24:00"]).slots?.length,1);
  assert.equal(parseRanges(["0000-0700;0700-2400"]).error,undefined);
  assert.equal(parseRanges(["23:00-07:00","0700-2259"]).time,"22:59");
  assert.equal(parseRanges(["23:00-07:00","0659-2300"]).error,"overlap");
  assert.equal(parseRanges(["0000-1200;1100-2400"]).time,"11:00");
  for (const raw of ["", "25:00-12:00", "07:00-07:00", "24:00-07:00","23:59-24:01","7:60-8:00"])
    assert.equal(parseRanges([raw]).error,"format");
});

test("a typed one-digit hour and a pasted night range keep minutes exact", async () => {
  const {maskTime,normalizeRanges,formatRanges} = await import("../src/features/monitor/electricity.ts");
  assert.equal(maskTime("7.00",4,true).value,"07:00");
  assert.equal(normalizeRanges("7.00-10.00; 1700-2100"),"07:00-10:00; 17:00-21:00");
  assert.equal(formatRanges(preset(3),3)[0],"23:00–07:00");
});

test("known tokens survive either completion order without pricing partial groups", () => {
  for (const end of [1500,2000,2500]) {
    const h=book();
    record(h,p,sample(t),sample(t+3000),"s",[
      {id:"ok",start:t+1000,end:t+2000,tokens:15,done:true},
      {id:"missing",start:t+1000,end:t+end,tokens:0,done:true,partial:true},
    ]);
    for (const period of ["Today","Session","Generation"]) {
      const s=total(h,period,"s",t);
      assert.equal(s.tokens,15);
      assert.equal(perThousand(s),null);
    }
  }
});

test("adjacent requests are independent and zero-duration tokens have no price", () => {
  const h=book();
  record(h,p,sample(t),sample(t+3000),"s",[
    {id:"missing",start:t,end:t+1000,tokens:0,done:true,partial:true},
    {id:"ok",start:t+1000,end:t+2000,tokens:15,done:true},
    {id:"instant",start:t+2400,end:t+2400,tokens:10,done:true},
  ]);
  const s=total(h,"Today","s",t);
  assert.equal(s.pricedTokens,15);
  assert.equal(s.tokens,25);
  assert.equal(s.genSeconds,1);
  assert.equal(s.partialTokens,true);
});

test("keyboard short times normalize on blur just like pasted times", async () => {
  const {maskTime}=await import("../src/features/monitor/electricity.ts");
  for (const [digits, expected] of [["700","07:00"],["930","09:30"],["0700","07:00"],["070","07:0"]]) {
    let v="";
    for(const c of digits) v=maskTime(v+c,v.length+1).value;
    assert.equal(maskTime(v,v.length,true).value,expected);
  }
});

test("a group spanning midnight can be persisted with tokens on their actual dates", () => {
  const {storage}=fixture(), db=energyStore(storage);
  const mid=new Date(2026,1,1).getTime(), start=mid-1500, end=mid+1500;
  const d=db.checkpoint({...db.read(),plan:p});
  record(d.history,p,sample(start),sample(end),"s",[
    {id:"a",start:start+10,end:mid-200,tokens:20,done:true},
    {id:"b",start:start+600,end:mid+1300,tokens:30,done:true},
  ]);
  db.append(d,start);
  const h=energyStore(storage).read().history;
  assert.equal(h.days[day(start)].sum.tokens,20);
  assert.equal(h.days[day(end)].sum.tokens,30);
  assert.equal(h.days[day(end)].sum.pricedTokens,50);
  assert.equal(total(h,"All time","s",end).tokens,50);
  assert.equal(perThousand(total(h,"All time","s",end)),perThousand(h.generation));
});

test("an instant inside a measured request invalidates just its group",()=>{
  const h=book();
  record(h,p,sample(t),sample(t+3000),"s",[
    {id:"a",start:t+100,end:t+2000,tokens:12,done:true},
    {id:"b",start:t+1100,end:t+1100,tokens:100,done:true,partial:true}
  ]);
  assert.equal(perThousand(h.generation),null);
  const sum=total(h,"Today","s",t);
  assert.equal(sum.tokens,112);
  assert.equal(perThousand(sum),null);
});

test("a single split zone still round trips as a full day",async()=>{
  const {parseRanges,formatRanges}=await import("../src/features/monitor/electricity.ts");
  const lines=formatRanges(splitSlot(initial,0,0),1);
  assert.deepEqual(lines,["00:00–24:00"]);
  assert.deepEqual(parseRanges(lines).slots,initial.slots);
});

test("the open day never rereads the full archive and observes another writer's reset",()=>{
  const {storage}=fixture(), get=storage.getItem;
  let reads=0;
  storage.getItem=k=>{if(k===key)reads++;return get(k)};
  const db=energyStore(storage), other=energyStore(storage);
  const d=db.checkpoint({...db.read(),plan:p});
  record(d.history,p,sample(t),sample(t+3000),"s",[]);
  db.append(d,t);
  reads=0;
  const next=db.read(false,day(t));
  record(next.history,p,sample(t+3000),sample(t+6000),"s",[]);
  db.append(next,t+3000);
  assert.equal(reads,0);
  const reset=other.read();
  erase(reset.history,day(t),day(t));
  other.checkpoint(reset);
  assert.throws(()=>db.append(next,t),/revision/);
  assert.equal(db.read(false,day(t)).history.last,0);
});

test("sensor cadence, including a duplicate, controls CPU energy independently of GPU cadence",()=>{
  for(const mode of ["both","cpu"] as const) {
    for(const stamps of [[0,0,6000],[0,2000,6000]]) {
      const h=book();
      const a=stamps.map((v,i)=>({...sample(t+3000*i),cpuStamp:t+v,cpu:stamps[1]?50+100*i:100}));
      const held=record(h,{...p,mode},a[0],a[1],"s",[])===false;
      assert.equal(held,stamps[1]===0);
      record(h,{...p,mode},held?a[0]:a[1],a[2],"s",[],false,undefined,held?a[1]:undefined);
      const s=total(h,"Today","s",t);
      const cpu=(stamps[1]?100*2+200*4:100*6)/3600000;
      assert.ok(Math.abs(s.cpu-cpu)<1e-12);
      assert.ok(Math.abs(s.kwh-cpu-(mode==="both"?200*6/3600000:0))<1e-12);
      assert.equal(s.missing,0);
    }
  }
});

test("a missing marker after a failed checkpoint reloads v1 data and blocks stale append",()=>{
  const {storage,m}=fixture();
  const a=energyStore(storage), b=energyStore(storage);
  const old=a.checkpoint({...a.read(),plan:p});
  const next=b.read();
  const write=storage.setItem;
  storage.setItem=(k,v)=>{if(k!==key&&k!==liveKey)throw Error("quota");write(k,v)};
  b.checkpoint({...next,plan:initial});
  assert.equal(m.size,1);
  assert.throws(()=>a.append(old,t),/revision/);
  assert.deepEqual(a.read(false,day(t)).plan,initial);
  storage.setItem=write;
  const d=a.read();
  record(d.history,initial,sample(t),sample(t+3000),"s",[]);
  a.append(d,t);
  assert.equal(energyStore(storage).read().history.last,t+3000);
});

test("a pending group survives a day checkpoint, a reload and deletion of the opening day",()=>{
  const {storage}=fixture(),db=energyStore(storage);
  const mid=new Date(2026,1,1).getTime(), start=mid-3000;
  const d=db.checkpoint({...db.read(),plan:p});
  const running={id:"b",start:start+600,end:mid,tokens:0,done:false};
  record(d.history,p,sample(start),sample(mid),"s",[
    {id:"a",start:start+10,end:mid-200,tokens:20,done:true},running]);
  db.append(d,start);
  const restored=energyStore(storage);
  const next=restored.read(false,day(mid));
  record(next.history,p,sample(mid),sample(mid+3000),"s",[
    {...running,end:mid+1300,tokens:30,done:true}]);
  restored.append(next,mid);
  const archived=restored.read();
  assert.equal(total(archived.history,"All time","s",mid).pricedTokens,50);
  erase(archived.history,day(start),day(start));
  restored.checkpoint(archived);
  assert.equal(energyStore(storage).read().history.days[day(mid)].sum.tokens,30);
});

test("CPU energy uses actual request boundaries, not polling fractions", () => {
  const h=book(), plan={...initial,mode:"cpu" as const, rates:["10"]};
  const stamps=[0,2000,6000];
  const points=stamps.map((ms,i)=>({...sample(t+3000*i),cpuStamp:t+ms,cpuAge:3000*i-ms}));
  const request=(at:number)=>({id:String(at),start:t+at,end:t+at+2000,tokens:50,done:true});
  record(h,plan,points[0],points[1],"s",[request(500)]);
  record(h,plan,points[1],points[2],"s",[request(3500)]);
  assert.ok(Math.abs(h.generation.cpu-200/3600000)<1e-12);
  const sum=total(h,"Today","s",t);
  assert.equal(sum.tokens,100);
  assert.equal(sum.pricedTokens,100);
  assert.ok(Math.abs(sum.genCost-4000/3600000)<1e-12);
  assert.ok(Math.abs(sum.kwh-600/3600000)<1e-12);
});

test("a late package sample cannot move energy across a tariff change",()=>{
  const h=book();
  const plan={...initial,mode:"cpu" as const,rates:["0","10"],
    slots:[{start:"00:00",zone:0},{start:"07:00",zone:1}]};
  const first={...sample(t-3000),cpuStamp:t-3000};
  const late={...sample(t),cpuStamp:t-1000,cpuAge:1000};
  const last={...sample(t+3000),cpuStamp:t+3000};
  record(h,plan,first,late,"s",[]);
  record(h,plan,late,last,"s",[]);
  const s=total(h,"Today","s",t);
  assert.ok(Math.abs(s.cost-3000/3600000)<1e-12);
  assert.equal(s.seconds,6);
});

test("a fast response after a slow one retains the clipped sensor tail",()=>{
  const h=book();
  const rows=[0,3000,6000,9000].map((ms,i)=>({...sample(t+ms+(i?200:1000)),cpuStamp:t+ms,cpuAge:0}));
  for(let i=1;i<rows.length;i++)record(h,p,rows[i-1],rows[i],"s",[]);
  const s=total(h,"Today","s",t);
  assert.equal(s.missing,0);
  assert.ok(Math.abs(s.cpu-820/3600000)<1e-12);
  assert.ok(Math.abs(s.gpu-1640/3600000)<1e-12);
});

test("deleting an opening day excludes only its spanning group after reload",()=>{
  const {storage}=fixture(),db=energyStore(storage);
  const mid=new Date(2026,1,1).getTime(), start=mid-3000;
  const d=db.checkpoint({...db.read(),plan:p});
  record(d.history,p,sample(start),sample(mid+3000),"s",[
    {id:"a",start:start+10,end:mid-200,tokens:20,done:true},
    {id:"b",start:start+600,end:mid+1300,tokens:30,done:true},
    {id:"c",start:mid+1500,end:mid+2500,tokens:10,done:true},
  ]);
  db.append(d,start);
  const next=energyStore(storage).read();
  erase(next.history,day(start),day(start));
  db.checkpoint(next);
  const h=energyStore(storage).read().history;
  for(const period of ["Today","Session","All time"]){
    const s=total(h,period,"s",mid+3000);
    assert.equal(s.tokens,40);
    assert.equal(s.pricedTokens,10);
    assert.equal(s.genSeconds,1);
    assert.ok(Math.abs(s.genCost-600/3600000)<1e-12);
  }
  assert.equal(h.generation.tokens,10);
});

test("upgrade includes the open v1 day and isolates later writes by an older tab",()=>{
  const {storage,m}=fixture(),v1="studio.electricity.v1";
  const history=book();
  const d={history,plan:p,revision:7};
  m.set(v1,JSON.stringify(d));
  record(history,p,sample(t),sample(t+3000),"s",[]);
  m.set(v1+".current",JSON.stringify({revision:7,history}));
  const db=energyStore(storage), next=db.read();
  assert.equal(next.history.last,t+3000);
  assert.equal(next.revision,7);
  db.checkpoint(next);
  const rollback=JSON.parse(m.get(v1)!);
  assert.equal(rollback.plan.rates[2],"9,5");
  m.set(v1,JSON.stringify({...rollback,revision:23,plan:initial}));
  const reopened=energyStore(storage).read();
  assert.deepEqual(reopened.plan,p);
  assert.equal(reopened.history.last,t+3000);
});

test("a failed v2 upgrade leaves the old checkpoint available for retry",()=>{
  const {storage,m}=fixture(),old="studio.electricity.v1";
  const raw=JSON.stringify({plan:p,revision:5,history:book()});
  m.set(old,raw);
  const db=energyStore(storage);
  const next=db.read();
  const write=storage.setItem;
  storage.setItem=(k,v)=>{if(k==="studio.electricity.v2") throw Error("quota");write(k,v)};
  assert.throws(()=>db.checkpoint(next),/quota/);
  assert.equal(m.get(old),raw);
  storage.setItem=write;
  assert.equal(energyStore(storage).read().revision,5);
});

test("an older reader sees a valid rollback snapshot without losing the v2 price",()=>{
  const {storage,m}=fixture(),db=energyStore(storage);
  const mid=new Date(2026,1,1).getTime(), start=mid-3000;
  const d=db.checkpoint({...db.read(),plan:p});
  record(d.history,p,sample(start),sample(mid+3000),"s",[
    {id:"a",start:start+10,end:mid-200,tokens:20,done:true},
    {id:"b",start:start+600,end:mid+1300,tokens:30,done:true},
  ]);
  db.append(d,start);
  db.rollbackSnapshot(db.read());
  const old=JSON.parse(m.get("studio.electricity.v1")!);
  assert.equal(old.history.days[day(mid)].sum.tokens,30);
  assert.equal(old.history.days[day(mid)].sum.pricedTokens,0);
  assert.equal(old.history.days[day(mid)].sum.partialTokens,true);
  assert.equal(energyStore(storage).read().history.days[day(mid)].sum.pricedTokens,50);
});

test("clearing an unrelated empty date preserves migrated token prices",()=>{
  const h=book(), mid=new Date(2026,1,1).getTime();
  record(h,p,sample(mid-3000),sample(mid+3000),"s",[
    {id:"a",start:mid-2900,end:mid-200,tokens:20,done:true},
    {id:"b",start:mid-1000,end:mid+1300,tokens:30,done:true},
  ]);
  for(const s of [h.days[day(mid)].sum,h.days[day(mid)].run]) delete s.crossing;
  erase(h,"2020-01-01","2020-01-02");
  assert.equal(total(h,"All time","s",mid).pricedTokens,50);
});

test("a token cannot be replayed into the ledger after deletion or a stale legacy response",()=>{
  const h=book();
  record(h,p,sample(t),sample(t+3000),"s",[
    {id:"a",start:t-3000,end:t-2000,tokens:70,done:true,partial:true}
  ]);
  assert.equal(total(h,"Today","s",t).tokens,0);
});
// The two /system snapshots both see idle, but the driver observed a short burst.
test("price the GPU burst inside a single poll and split tariff at the real boundary", () => {
  const b = book();
  const plan = { ...p, mode: "gpu" as const };
  const at = t - 1500;
  const gpuTrace: [number, number][] = Array.from({length: 13}, (_, i) =>
    [at + i * 250, i >= 4 && i <= 8 ? 340 : 40]);
  const start = {...sample(at), gpu:40};
  const end = {...sample(at + 3000), gpu:40, gpuTrace};
  record(b, plan, start, end, "s", [
    {start:t-500,end:t+500,done:true,tokens:100, id:"r"},
  ]);
  assert.ok(Math.abs(b.generation.gpu - 340 / 3600000) < 1e-12);
  const cost = 340 * (2 + 9.5) / 2 / 3600000;
  assert.ok(Math.abs(b.generation.cost - cost) < 1e-12);
  assert.ok(Math.abs(perThousand(b.generation)! - cost * 10) < 1e-12);
  assert.ok(Math.abs(b.days[day(t)].sum.gpu - (40*3+300*1.25)/3600000) < 1e-12);
  assert.equal(JSON.stringify(b).includes("gpuTrace"), false);
});

test("a later NVML hole retains the measured peak held for the CPU clock", () => {
  const gpuTrace: [number, number][] = [];
  for (let ms = 0; ms <= 6000; ms += 100)
    gpuTrace.push([t + ms, ms >= 2100 && ms <= 2500 ? 320 : 20]);
  for (const trace of [gpuTrace.filter(([at]) => at <= t+1800 || at >= t+2700),
    gpuTrace.slice(0, 20), undefined]) {
    const b = book();
    const mid = {...sample(t+3000), cpuStamp:t+1500, gpu:20, gpuTrace:gpuTrace.slice(0,31)};
    record(b, p, {...sample(t), cpuStamp:t, gpu:20}, mid, "s", [
      { id:"r", start:t+2100, end:t+2500, done:true, tokens:100 },
    ]);
    assert.equal(b.last, t+1500);
    record(b, p, mid, {...sample(t+6000), cpuStamp:t+6000, gpu:20, gpuTrace:trace}, "s", []);
    assert.ok(Math.abs(b.generation.gpu * 3600000 - 128) < 1e-8, String(b.generation.gpu * 3600000));
    assert.equal(b.generation.estimated, undefined);
    assert.equal(b.days[day(t)].sum.estimated, undefined);
    assert.equal(b.days[day(t)].sum.pricedTokens, 100);
    assert.ok(Math.abs(b.days[day(t)].sum.gpu * 3600000 - 270) < 1e-8);
  }
});

test("generation price flags across periods exclude estimates during idle time", () => {
  const priced = { ...empty(), genSeconds: 1, genCost: 0.5, tokens: 50 };
  for (const period of ["Today", "Month", "All time", "Session"]) {
    assert.equal(report({ ...priced, estimated:true }, period, false).estimatedReply, false);
    const r = report({ ...priced, genEstimated:1 }, period, false);
    assert.equal(r.estimatedReply, true);
    assert.equal(r.tokenPrice, 10);
  }
  assert.equal(report({ ...priced, estimated:true }, "Generation", false).estimatedReply, true);
});

test("a gap before midnight marks the quote but not the next day's measured energy", () => {
  const midnight = new Date(2026,1,1).getTime();
  const gpuTrace: [number,number][] = [];
  for (let ms = -1500; ms <= 1500; ms += 100)
    if (ms <= -1200 || ms >= -400) gpuTrace.push([midnight+ms, 40]);
  const b = book();
  record(b, p, sample(midnight-1500), {...sample(midnight+1500),gpuTrace}, "s", [
    { id:"r", start:midnight-700, end:midnight+500, done:true, tokens:50 },
  ]);
  assert.equal(b.generation.estimated, true);
  const completed = b.days[day(midnight)];
  for (const s of [completed.sum, completed.run]) {
    assert.equal(s.estimated, undefined);
    assert.equal(s.genEstimated, 1);
    assert.equal(s.crossing?.genEstimated, 1);
  }
  assert.equal(total(b, "All time", "s", midnight).genEstimated, 1);
  assert.equal(b.days[day(midnight - 1)].sum.estimated, true);
  assert.equal(b.days[day(midnight)].sum.pricedTokens, 50);
  erase(b, day(midnight - 1), day(midnight - 1));
  assert.equal(completed.sum.genEstimated ?? 0, 0);
  assert.equal(completed.sum.estimated, undefined);
});

test("only overlapping charges inherit an NVML gap, and the marker survives reload", () => {
  const gpuTrace: [number, number][] = [];
  for (let ms = 0; ms <= 3000; ms += 100) {
    if (ms === 0 || ms >= 700) gpuTrace.push([t + ms, ms >= 900 && ms <= 2000 ? 320 : 20]);
  }
  for (const [start, end, joules, estimated] of [[900, 2000, 352, false], [100, 600, 10, true]] as const) {
    const b = book();
    const plan = { ...p, mode: "gpu" as const };
    record(b, plan, {...sample(t), gpu:20}, {...sample(t+3000), gpu:20, gpuTrace}, "s", [
      { id:"r", start:t+start, end:t+end, done:true, tokens:100 },
    ]);
    assert.ok(Math.abs(b.generation.gpu * 3600000 - joules) < 1e-8);
    assert.ok(Math.abs(b.generation.cost - joules * price(plan, t)! / 3600000) < 1e-12);
    assert.equal(!!b.generation.estimated, estimated);
    assert.equal(b.days[day(t)].sum.pricedTokens, 100);
    assert.equal(perThousand(b.generation), b.generation.genCost * 1000 / 100);
    const local = new Map<string, string>([[key, JSON.stringify({plan, revision:1, history:b})]]);
    const loaded = energyStore({
      getItem: k => local.get(k) ?? null,
      setItem: (k,v) => { local.set(k,v); },
      removeItem: k => { local.delete(k); },
    }).read();
    for (const period of ["Today", "Session", "Month", "All time"]) {
      const sum = total(loaded.history, period, "s", t);
      assert.equal(sum.estimated, true);
      assert.equal(sum.missing, 0);
      assert.ok(Math.abs(sum.gpu * 3600000 - 420) < 1e-8);
    }
  }
});

test("a stale, corrupt or incomplete GPU trace falls back to the existing endpoints", () => {
  for (const trace of [
    [], [[-1000, 40],[-750, 400]], [[0, 40],[1500, 400],[3000, 40]],
    [[0, 40],[250, 400],[240, 40]], [[0, -4],[250, 400],[500, 40]],
    [[0, 40],[250, NaN],[500, 40]], [[0, 40],[250, Infinity],[500, 40]],
  ]) {
    const b = book();
    const gpuTrace = trace.map(([dt,w]):[number,number] => [t+dt,w]);
    const end = {...sample(t+500), gpu:60, gpuTrace};
    record(b, p, {...sample(t),gpu:40}, end, "s", []);
    assert.ok(Math.abs(b.days[day(t)].sum.gpu - 25/3600000) < 1e-12);
  }
});

test("overlapping history through a deferred CPU boundary does not count a peak twice", () => {
  const b = book();
  const one = {...sample(t),gpu:40,cpuStamp:t, cpuAge:0};
  const gpuTrace: [number, number][] = Array.from({length:25}, (_,i) =>
    [t+i*250,i===10 ? 340 : 40]);
  const two = {...sample(t+3000),gpu:40,cpuStamp:t+2000,cpuAge:1000,gpuTrace:gpuTrace.slice(0,13)};
  const three = {...sample(t+6000),gpu:40,cpuStamp:t+6000,cpuAge:0,gpuTrace};
  const reply = {id:"one",start:t+2250,end:t+2750,done:true,tokens:60};
  record(b,p,one,two,"s",[reply]);
  record(b,p,two,three,"s",[]);
  const s=b.days[day(t)].sum;
  assert.ok(Math.abs(s.gpu - (40*6+300*0.25)/3600000) < 1e-12);
  assert.ok(Math.abs(b.generation.gpu - (40*0.5+300*0.25)/3600000) < 1e-12);
  assert.equal(s.tokens,60);
});

test("an unsettled GPU tail waits for real readings without losing the completion", () => {
  const b = book();
  const plan = {...p, mode:"gpu" as const};
  const trace = (n: number): [number, number][] => Array.from({length:n}, (_,i) =>
    [t+i*250,i===12 ? 340 : 40]);
  const first = {...sample(t),gpu:40};
  const second = {...sample(t+3000),gpu:40,gpuTrace:trace(12)};
  const third = {...sample(t+6000),gpu:40,gpuTrace:trace(25)};
  record(b,plan,first,second,"s",[
    {id:"r", start:t+2500,end:t+3000,tokens:40,done:true},
  ]);
  assert.equal(b.last,t+2750);
  assert.equal(b.generation.tokens,0);
  record(b,plan,second,third,"s",[]);
  assert.equal(b.generation.tokens,40);
  assert.ok(Math.abs(b.generation.gpu - (40*.5+300*.125)/3600000)<1e-12);
  assert.equal(b.days[day(t)].sum.seconds,6);
});

test("fractional driver stamps do not reopen a running group on every poll", () => {
  const b = book();
  const plan = {...p, mode: "gpu" as const};
  const point = (ms: number) => ({
    ...sample(t+ms), gpu:300,
    gpuTrace:Array.from({length: 32}, (_,i):[number,number] => [t+ms-7999.75+i*250,300]),
  });
  const reply={id:"r", start:t+500, end:t+3000, done:false, tokens:0};
  record(b,plan,point(0),point(3000),"s",[reply]);
  record(b,plan,point(3000),point(6000),"s",[{...reply,end:t+5500,done:true,tokens:50}]);
  assert.equal(b.generation.seconds,5);
  assert.equal(b.generation.incomplete,false);
  assert.equal(b.days[day(t)].sum.pricedTokens,50);
});

test("the meter settles an overlapping GPU trace exactly once across polls", () => {
  const first: [number,number][] = [[t,40],[t+250,340],[t+750,340],[t+950.8,40]];
  const more: [number,number][] = [...first,[t+1250,40],[t+1750,40],[t+2000,40]];
  for (const gpuTrace of [more, undefined]) {
    const b = book();
    const plan = {...p,mode:"gpu" as const};
    const a = {...sample(t),gpu:40};
    const mid = {...a,t:t+1000,gpuTrace:first};
    record(b,plan,a,mid,"s",[]);
    assert.equal(b.last,t+950);
    record(b,plan,mid,{...a,t:t+2000,gpuTrace},"s",[]);
    const joules = 2*40 + 300*(0.125+0.5+0.1004);
    assert.ok(Math.abs(b.days[day(t)].sum.gpu*3600000-joules)<1e-4);
  }
});

test("late metadata preserves known completions without pricing an unmeasured gap", () => {
  const h=book();
  record(h,p,sample(t),sample(t+3000),"s",[
    {id:"first",start:t+500,end:t+2000,tokens:50,done:true}]);
  record(h,p,sample(t+3000),sample(t+20000),"s",[
    {id:"second",start:t+5000,end:t+15000,tokens:750,done:true}]);
  const s=total(h,"Today","s",t);
  assert.equal(s.tokens,800);
  assert.equal(s.pricedTokens,50);
  assert.equal(s.missing,17);
  assert.equal(h.generation.tokens,750);
  assert.equal(perThousand(h.generation),null);
});
test("an unpriced completion after a wall clock jump is counted once",()=>{
  const h=book();
  record(h,p,{...sample(t),mono:0},{...sample(t+13000),mono:3000},"s",[
    {id:"new",start:t+10000,end:t+12000,tokens:38,done:true}]);
  assert.equal(h.generation.tokens,38);
  assert.equal(total(h,"Today","s",t).tokens,38);
  assert.equal(total(h,"Today","s",t).kwh,0);
});
test("both stamped devices use the same elapsed duration after small drift",()=>{
  const h=book();
  record(h,p,{...sample(t),cpuStamp:t,mono:0},{...sample(t+3500),cpuStamp:t+3500,mono:3000},"s",[]);
  const s=total(h,"Today","s",t);
  assert.ok(Math.abs(s.cpu*3600000-300)<1e-8);
  assert.ok(Math.abs(s.gpu*3600000-600)<1e-8);
});
test("intermediate CPU publications affect the request and price between browser polls",()=>{
  const h=book();
  const a={...sample(t),cpuStamp:t,cpu:40};
  const z={...sample(t+5000),cpuStamp:t+4000,cpu:40,
    cpuTrace:[[t,40],[t+2000,140],[t+4000,40]] as [number,number][]};
  record(h,p,a,z,"s",[{id:"peak",start:t+1000,end:t+3000,tokens:25,done:true}]);
  assert.ok(Math.abs(h.generation.cpu*3600000-230)<1e-8);
  assert.ok(Math.abs(h.generation.cost*3600000-630*9.5)<1e-7);
});
test("GPU billing preserves independent CPU energy with and without request cuts",()=>{
  for (const active of [true,false]) {
    const h=book(),plan={...p,mode:"gpu" as const};
    const at=(i:number)=>({...sample(t+3000*i),cpuStamp:t+3000*i-100-1000*(i%2),cpuAge:100+1000*(i%2)});
    for(let i=1;i<=6;i++){
      const now=at(i);
      record(h,plan,at(i-1),now,"s",active?[
        {id:String(i),start:now.t-2800,end:now.t-1500,tokens:50,done:true}]:[]);
    }
    const s=total(h,"Today","s",t);
    assert.ok(Math.abs(s.cpu*3600000-1790)<1e-7);
    assert.ok(Math.abs(s.kwh*3600000-3600)<1e-7);
    assert.equal(s.missing,0);
  }
});
test("a change of GPU set cannot become a trusted price",()=>{
  const h=book(),a={...sample(t),gpu:400,gpuSet:"a,b"},z={...sample(t+3000),gpu:40,gpuSet:"a"};
  record(h,p,a,z,"s",[{id:"g",start:t+100,end:t+2900,tokens:50,done:true}]);
  assert.ok(Math.abs(h.generation.missing-2.8)<1e-10);
  assert.equal(perThousand(h.generation),null);
  record(h,p,z,{...z,t:t+6000},"s",[]);
  assert.ok(Math.abs(total(h,"Today","s",t).gpu*3600000-120)<1e-8);
});

test("a completion after a gap retains its tokens but no price",()=>{
  const h=book(), q={id:"gap",start:t+500,done:false,tokens:0};
  record(h,p,sample(t),sample(t+3000),"s",[{...q,end:t+3000}]);
  record(h,p,sample(t+3000),sample(t+20000),"s",[{...q,end:t+20000}]);
  record(h,p,sample(t+20000),sample(t+23000),"s",[{...q,end:t+22000,done:true,tokens:750}]);
  const s=total(h,"Today","s",t);
  assert.equal(s.tokens,750);
  assert.equal(perThousand(s),null);
  assert.equal(s.missing,17);
});
test("duplicate package publication preserves the unbilled CPU tail",()=>{
  const h=book(), plan={...p,mode:"gpu" as const};
  const stamps=[0,2000,2000,8000,12000];
  const at=(i:number)=>({...sample(t+i*3000),cpuAge:i*3000-stamps[i],cpuStamp:t+stamps[i]});
  for(let i=1;i<5;i++) record(h,plan,at(i-1),at(i),"s",[]);
  const s=total(h,"Today","s",t);
  assert.ok(Math.abs(s.cpu*3600000-1200)<1e-8);
  assert.ok(Math.abs(s.kwh*3600000-2400)<1e-8);
});
