// SPDX-License-Identifier: AGPL-3.0-only
export type Mode = "both" | "gpu" | "cpu";
export type Slot = { start: string; zone: number };
export type Plan = {
  currency: string;
  mode: Mode;
  extra: number;
  efficiency: number;
  rates: string[];
  slots: Slot[];
  enabled: boolean;
};
export const initial: Plan = {
  currency: "RUB",
  mode: "gpu",
  extra: 0,
  efficiency: 100,
  rates: [""],
  slots: [{ start: "00:00", zone: 0 }],
  enabled: false,
};
export function preset(count: number): Slot[] {
  const starts =
    count === 1
      ? ["00:00"]
      : count === 2
        ? ["00:00", "07:00", "23:00"]
        : ["00:00", "07:00", "10:00", "17:00", "21:00", "23:00"];
  return starts.map((start, i) => ({
    start,
    zone: (count === 3 ? [0, 2, 1, 2, 1, 0] : [0, 1, 0])[i],
  }));
}
export function valid(p: Plan) {
  if (
    !p ||
    typeof p.enabled !== "boolean" ||
    typeof p.currency !== "string" ||
    !Number.isFinite(p.efficiency) ||
    !Array.isArray(p.rates) ||
    !Array.isArray(p.slots) ||
    !p.slots.every((s) => s && typeof s.start === "string") ||
    !p.rates.every((r) => typeof r === "string")
  )
    return false;
  const zones = new Set(p.slots.map((s) => s.zone));
  return (
    /^[A-Z]{3}$/.test(p.currency) &&
    ["both", "cpu", "gpu"].includes(p.mode) &&
    Number.isFinite(p.extra) &&
    p.extra >= 0 &&
    p.extra <= 100000 &&
    p.efficiency >= 1 &&
    p.efficiency <= 100 &&
    p.rates.length >= 1 &&
    p.rates.length <= 1440 &&
    p.rates.every(
      (r, i) => (r === "" || /^\d{1,8}([.,]\d{1,8})?$/.test(r)) && zones.has(i),
    ) &&
    p.slots.length <= 1440 &&
    p.slots[0]?.start === "00:00" &&
    p.slots.every(
      (s, i) =>
        /^([01]\d|2[0-3]):[0-5]\d$/.test(s.start) &&
        (!i || s.start > p.slots[i - 1].start) &&
        Number.isInteger(s.zone) &&
        s.zone >= 0 &&
        s.zone < p.rates.length,
    )
  );
}
const pad = (n: number) => String(n).padStart(2, "0");
export function day(t: number) {
  const d = new Date(t);
  return [d.getFullYear(), pad(d.getMonth() + 1), pad(d.getDate())].join("-");
}
export function price(p: Plan, t: number) {
  const d = new Date(t),
    time = pad(d.getHours()) + ":" + pad(d.getMinutes());
  let z = 0;
  for (const s of p.slots) {
    if (s.start > time) break;
    z = s.zone;
  }
  const r = p.rates[z];
  return r === "" ? null : Number(r.replace(",", "."));
}
export type Sample = { t: number; cpu: number | null; gpu: number | null };
export type RequestWindow = {
  start: number;
  end: number;
  tokens: number;
  done: boolean;
  id?: string;
  partial?: boolean;
};
export type Sum = {
  cpu: number;
  gpu: number;
  kwh: number;
  seconds: number;
  missing: number;
  unpriced: number;
  cost: number;
  tokens: number;
  pricedTokens?: number;
  genCost: number;
  genSeconds: number;
  incomplete: boolean;
};
export function empty(): Sum {
  return {
    cpu: 0,
    gpu: 0,
    kwh: 0,
    seconds: 0,
    missing: 0,
    unpriced: 0,
    cost: 0,
    tokens: 0,
    genCost: 0,
    genSeconds: 0,
    incomplete: false,
  };
}
export type Book = {
  days: Record<string, { sum: Sum; run: Sum; session: string }>;
  generation: Sum;
  end: number;
  start: number;
  last: number;
  running?: string[];
  pending?: boolean;
};
export function book(): Book {
  return { days: {}, generation: empty(), end: 0, start: 0, last: 0 };
}
export function watts(p: Plan, s: Sample) {
  const a = p.mode === "gpu" ? 0 : s.cpu,
    b = p.mode === "cpu" ? 0 : s.gpu;
  if (
    a == null ||
    b == null ||
    !Number.isFinite(a) ||
    !Number.isFinite(b) ||
    a < 0 ||
    b < 0
  )
    return null;
  return ((a + b + p.extra) * 100) / p.efficiency;
}
export function total(b: Book, period: string, session: string, t: number) {
  if (period === "Generation") return b.generation;
  const out = empty(),
    key = day(t);
  for (const [date, row] of Object.entries(b.days)) {
    if (
      (period === "Today" && date !== key) ||
      (period === "Month" && date.slice(0, 7) !== key.slice(0, 7)) ||
      (period === "Session" && row.session !== session)
    )
      continue;
    const s = period === "Session" ? row.run : row.sum;
    out.pricedTokens =
      (out.pricedTokens ?? 0) +
      (s.pricedTokens ?? (s.incomplete ? 0 : s.tokens));
    for (const k of Object.keys(out) as (keyof Sum)[]) {
      if (k === "pricedTokens") continue;
      if (k === "incomplete") out.incomplete ||= s.incomplete;
      else out[k] += s[k];
    }
  }
  return out;
}
export function erase(b: Book, from: string, to: string) {
  if (!from || !to || from > to) throw Error("Invalid date range");
  for (const d of Object.keys(b.days))
    if (d >= from && d <= to) delete b.days[d];
  if (!Object.keys(b.days).length) b.last = 0;
  if (day(b.start) <= to && day(b.end) >= from) {
    b.generation = empty();
    b.start = b.end = 0;
    b.pending = false;
    b.running = [];
  }
}
export function perThousand(s: Sum) {
  const count = s.pricedTokens ?? s.tokens;
  return count > 0 && s.genSeconds > 0 && !s.incomplete
    ? (s.genCost * 1000) / count
    : null;
}
// Split at local minute and request boundaries. Concurrent requests share the same watts.
export function record(
  b: Book,
  p: Plan,
  a: Sample,
  z: Sample,
  session: string,
  requests: RequestWindow[],
) {
  const dt = z.t - a.t;
  if (dt <= 0 || dt > 15000 || a.t < b.last) return;
  const continuing = b.pending && b.end === a.t && b.last === a.t;
  const lost = b.running?.some((id) => !requests.some((q) => q.id === id));
  if (b.pending && (!continuing || lost || !requests.length))
    b.generation.incomplete = true;
  const prior = new Set(continuing ? b.running : []);
  b.running = requests.filter((q) => !q.done && q.id).map((q) => q.id!);
  b.pending = false;
  b.last = z.t;
  const wa = watts(p, a),
    wz = watts(p, z);
  const cuts = new Set([a.t, z.t]);
  for (let m = Math.floor(a.t / 60000) * 60000 + 60000; m < z.t; m += 60000)
    cuts.add(m);
  const entries = requests.filter(
    (r) => r.end > a.t && r.start < z.t && r.end > r.start,
  );
  for (const r of entries) {
    cuts.add(Math.max(a.t, r.start));
    cuts.add(Math.min(z.t, r.end));
  }
  const times = [...cuts].sort((x, y) => x - y);
  for (let i = 1; i < times.length; i++) {
    const l = times[i - 1],
      r = times[i],
      secs = (r - l) / 1000,
      frac = (l - a.t + (r - a.t)) / (2 * dt);
    const row = (b.days[day(l)] ??= { sum: empty(), run: empty(), session });
    if (row.session !== session) {
      row.session = session;
      row.run = empty();
    }
    const rate = price(p, l);
    const energy = (x: number, y: number) =>
      ((x + (y - x) * frac) * secs) / 3600000;
    const kwh = wa == null || wz == null ? null : energy(wa, wz);
    const active = entries.filter((q) => q.start < r && q.end > l);
    const targets = [row.sum, row.run];
    if (active.length) {
      if (b.end !== l || (l === a.t && !continuing)) {
        b.generation = empty();
        b.start = l;
      }
      if (
        active.some(
          (q) => q.partial || (q.start < a.t && !(q.id && prior.has(q.id))),
        )
      )
        b.generation.incomplete = true;
      b.end = r;
      targets.push(b.generation);
    }
    for (const s of targets) {
      if (a.cpu != null && z.cpu != null) s.cpu += energy(a.cpu, z.cpu);
      if (a.gpu != null && z.gpu != null) s.gpu += energy(a.gpu, z.gpu);
      if (kwh == null) s.missing += secs;
      else {
        s.seconds += secs;
        s.kwh += kwh;
        if (rate == null) s.unpriced += kwh;
        else s.cost += kwh * rate;
      }
      if (s === b.generation) {
        s.genSeconds += secs;
        if (kwh == null || rate == null) s.incomplete = true;
        else s.genCost += kwh * rate;
        for (const q of active)
          if (q.done && q.end === r) {
            if (q.tokens > 0) s.tokens += q.tokens;
            else s.incomplete = true;
          }
      }
    }
    // Attribute the union once, on completion. Unfinished or partial windows
    // must not contaminate the denominator of future complete generations.
    if (active.length) {
      b.pending =
        active.some((q) => !q.done || q.end > r) ||
        entries.some((q) => q.start === r);
      const g = b.generation;
      if (
        !b.pending &&
        g.tokens > 0 &&
        !active.some(
          (q) => q.partial || (q.start < a.t && !(q.id && prior.has(q.id))),
        )
      ) {
        for (const target of [row.sum, row.run]) {
          target.pricedTokens ??= target.incomplete ? 0 : target.tokens;
          target.tokens += g.tokens;
          if (g.incomplete) continue;
          target.genSeconds += g.genSeconds;
          target.genCost += g.genCost;
          target.pricedTokens += g.tokens;
        }
      }
    }
  }
}

function bounds(p: Plan, i: number) {
  const minutes = (v: string) =>
    Number(v.slice(0, 2)) * 60 + Number(v.slice(3));
  const a = minutes(p.slots[i].start),
    b = p.slots[i + 1] ? minutes(p.slots[i + 1].start) : 1440;
  return { a, b };
}
export function canSplit(p: Plan, i: number) {
  const { a, b } = bounds(p, i);
  return b - a >= 2 && p.slots.length < 1440;
}
export function splitSlot(p: Plan, i: number, zone: number): Slot[] {
  if (!canSplit(p, i)) return p.slots;
  const { a, b } = bounds(p, i);
  const n = Math.floor((a + b) / 2);
  const slots = p.slots.slice();
  slots.splice(i + 1, 0, {
    start: pad(Math.floor(n / 60)) + ":" + pad(n % 60),
    zone,
  });
  return slots;
}
export function addZone(p: Plan): Plan {
  for (let i = p.slots.length - 1; i >= 0; i--) {
    const slots = splitSlot(p, i, p.rates.length);
    if (slots !== p.slots) return { ...p, slots, rates: [...p.rates, ""] };
  }
  return p;
}
export function removeZone(p: Plan, index: number): Plan {
  if (p.rates.length <= 1) return p;
  const slots = p.slots.map((s) => ({
    ...s,
    zone: s.zone === index ? 0 : s.zone > index ? s.zone - 1 : s.zone,
  }));
  return {
    ...p,
    rates: p.rates.filter((_, i) => i !== index),
    slots: slots.filter((s, i) => !i || slots[i - 1].zone !== s.zone),
  };
}

export type Disk = { plan: Plan; history: Book; revision: number };
export const key = "studio.electricity.v1";
export const liveKey = key + ".current";
function checkHistory(h: Book) {
  const sum = (s: Sum) =>
    s &&
    (s.pricedTokens === undefined ||
      (Number.isSafeInteger(s.pricedTokens) &&
        s.pricedTokens >= 0 &&
        s.pricedTokens <= s.tokens)) &&
    Object.keys(empty()).every((k) => {
      const n = s[k as keyof Sum];
      return k === "incomplete"
        ? typeof n === "boolean"
        : typeof n === "number" && Number.isFinite(n) && n >= 0;
    });
  if (
    !h ||
    ![h.last, h.start, h.end].every((n) => Number.isSafeInteger(n) && n >= 0) ||
    h.start > h.end ||
    !sum(h.generation) ||
    !h.days ||
    typeof h.days !== "object" ||
    Array.isArray(h.days) ||
    (h.pending !== undefined && typeof h.pending !== "boolean") ||
    (h.running !== undefined &&
      (!Array.isArray(h.running) ||
        !h.running.every((x) => typeof x === "string"))) ||
    !Object.entries(h.days).every(
      ([d, v]) =>
        /^\d{4}-\d\d-\d\d$/.test(d) &&
        day(Date.parse(d + "T12:00:00")) === d &&
        v &&
        typeof v.session === "string" &&
        sum(v.sum) &&
        sum(v.run),
    )
  )
    throw Error("Invalid energy history");
}
// Full v1 checkpoint plus one replaceable day. Write the new revision first:
// a crash before removing the old delta cannot resurrect deleted days.
export function energyStore(
  storage: Pick<Storage, "getItem" | "setItem" | "removeItem">,
) {
  let cached: Disk | undefined,
    baseline: string | null = null;
  function read(refresh = true): Disk {
    const raw = storage.getItem(key);
    if (refresh || !cached || raw !== baseline) {
      const d: Disk =
        raw === null
          ? { plan: initial, history: book(), revision: 0 }
          : JSON.parse(raw);
      if (!valid(d.plan) || !Number.isSafeInteger(d.revision) || d.revision < 0)
        throw Error("Invalid energy settings");
      checkHistory(d.history);
      cached = d;
      baseline = raw;
    }
    const base = cached!;
    const delta = storage.getItem(liveKey);
    if (!delta)
      return {
        ...base,
        history: { ...base.history, days: { ...base.history.days } },
      };
    const live = JSON.parse(delta);
    if (
      !Number.isSafeInteger(live.revision) ||
      live.revision < 0 ||
      live.revision > base.revision
    )
      throw Error("Invalid revision");
    if (live.revision < base.revision)
      return {
        ...base,
        history: { ...base.history, days: { ...base.history.days } },
      };
    checkHistory(live.history);
    return {
      ...base,
      history: {
        ...live.history,
        days: { ...base.history.days, ...live.history.days },
      },
    };
  }
  function checkpoint(d: Disk) {
    const next = { ...d, revision: d.revision + 1 };
    checkHistory(next.history);
    const raw = JSON.stringify(next);
    storage.setItem(key, raw);
    cached = next;
    baseline = raw;
    storage.removeItem(liveKey);
    return next;
  }
  function append(d: Disk, previous: number) {
    const h = d.history,
      date = day(h.last);
    if (
      !cached ||
      cached.revision !== d.revision ||
      storage.getItem(key) !== baseline
    )
      throw Error("revision");
    const old = storage.getItem(liveKey);
    if (
      !h.days[date] ||
      date !== day(previous) ||
      (old && day(JSON.parse(old).history.last) !== date)
    )
      return checkpoint(d);
    const history = { ...h, days: { [date]: h.days[date] } };
    checkHistory(history);
    storage.setItem(liveKey, JSON.stringify({ revision: d.revision, history }));
    return d;
  }
  return { read, checkpoint, append };
}
