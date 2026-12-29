// SPDX-License-Identifier: AGPL-3.0-only
import { gpuInterval, integral, joinPoints, packagePoints, sensorClock, tail, type Point } from "./sensor-energy.ts";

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
const hhmm = /^([01]\d|2[0-3]):[0-5]\d$/;
export function maskTime(raw: string, position: number, finish = false) {
  const clean = raw.replace(/[.,]/g, ":").replace(/[^0-9:]/g, "");
  const digits = clean.replace(/:/g, "");
  const short = clean.indexOf(":") === 1 ||
    (finish && digits.length === 3 && (!clean.includes(":") || Number(digits.slice(0,2)) > 23));
  const number = ((short ? "0" : "") + digits).slice(0, 4);
  const colon = number.length > 2 || (number.length === 2 && clean.includes(":"));
  const value = colon ? number.slice(0,2) + ":" + number.slice(2) : number;
  const before = raw.slice(0,position);
  const count = before.replace(/\D/g, "").length + (short && position > 0 ? 1 : 0);
  const caret = count + (colon && (count > 2 || before.includes(":")) ? 1 : 0);
  return {value, caret:Math.min(value.length,caret)};
}

function minutes(value: string) {
  const match = /^(\d{1,2})[:.]?(\d{2})$/.exec(value);
  if (!match || +match[2] >= 60) return -1;
  return +match[1] * 60 + +match[2];
}
function clock(n: number) {
  return pad(Math.floor(n / 60)) + ":" + pad(n % 60);
}

type ScheduleResult = { slots?: Slot[]; error?: "format" | "gap" | "overlap"; time?: string; zone?: number };

// Half-open ranges permit adjacent prices. A night rate can cross midnight.
export function parseRanges(zones: string[]): ScheduleResult {
  const spans: {start:number; end:number; zone:number}[] = [];
  for (const [zone, line] of zones.entries()) {
    const ranges = line.split(/[;,\n]+/).map(x => x.trim()).filter(Boolean);
    if (!ranges.length) return {error:"format",zone};
    for (const range of ranges) {
      const pair = range.split(/\s*[-–—]\s*/);
      const start = minutes(pair[0]), end = minutes(pair[1] ?? "");
      if (pair.length !== 2 || start < 0 || start >= 1440 ||
          end < 0 || end > 1440 || start === end || spans.length >= 1440)
        return {error:"format",zone};
      if (start < end) spans.push({start,end,zone});
      else {
        spans.push({start,end:1440,zone});
        if (end > 0) spans.push({start:0,end,zone});
      }
    }
  }
  spans.sort((a,b) => a.start-b.start);
  const slots: Slot[] = [];
  let next = 0;
  for (const {start,end,zone} of spans) {
    if (start !== next) return start < next
      ? {error:"overlap",time:clock(start),zone} : {error:"gap",time:clock(next)};
    slots.push({start:clock(start),zone});
    next = end;
  }
  return next === 1440 ? {slots} : {error:"gap",time:clock(next)};
}

export function formatRanges(slots: Slot[], count: number) {
  if (count === 1 && slots.length && slots.every(s => s.zone === 0) &&
      slots[0].start === "00:00" && slots.every((s,i) => hhmm.test(s.start) &&
        (i === 0 || s.start > slots[i - 1].start))) return ["00:00–24:00"];
  const lines = Array.from({length:count}, () => [] as string[]);
  for (const [i,slot] of slots.entries())
    lines[slot.zone]?.push(slot.start + "–" + (slots[i+1]?.start ?? "24:00"));
  if (slots.length > 1 && slots[0].zone === slots.at(-1)?.zone) {
    const night = lines[slots[0].zone];
    if (night?.length > 1) {
      night.pop();
      night[0] = slots.at(-1)!.start + "–" + slots[1].start;
    }
  }
  return lines.map(line => line.join("; "));
}

export function normalizeRanges(value: string) {
  return value.replace(/(^|[-–—;,\s])(\d{1,2}[:.]?\d{2})(?=$|[-–—;,\s])/g,
    (match, before, time) => {
      const n = minutes(time);
      return n >= 0 && n <= 1440 ? before + clock(n) : match;
    });
}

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
        hhmm.test(s.start) &&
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
  let low = 0, high = p.slots.length;
  while (low + 1 < high) {
    const mid = (low + high) >>> 1;
    if (p.slots[mid].start <= time) low = mid;
    else high = mid;
  }
  const r = p.rates[p.slots[low].zone];
  return r === "" ? null : Number(r.replace(",", "."));
}
export type Sample = { sync?: {offset:number;latency:number}; cpuTrace?: [number, number][]; gpuSet?: string; gpuTrace?: [number, number][]; t: number; cpuStamp?: number; cpuAge?: number; mono?: number; zone?: number; cpu: number | null; gpu: number | null };
export type RequestWindow = {
  start: number;
  end: number;
  tokens: number;
  done: boolean;
  id?: string;
  partial?: boolean;
  recovered?: boolean;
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
  // Tokens completed on an earlier date but priced when this group closed.
  carriedTokens?: number;
  // At most one connected group can span any given midnight.
  crossing?: { first: string; seconds: number; cost: number; tokens: number; carried: number; genEstimated?: number };
  // Only priced groups. Interpolated idle time does not affect a reply.
  genEstimated?: number;
  genCost: number;
  genSeconds: number;
  incomplete: boolean;
  partialTokens?: boolean;
  estimated?: boolean;
  meter?: string;
};
export function empty() {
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
type PlanChange = { at: number; before: Plan };
// This state belongs to the active sampler. Never serialize requests or rate
// changes. A new sampler resumes at the last durable, fully measured boundary.
export const deferred = Symbol("unsettled sensor interval");
type Deferred = {
  through: number;
  cpuThrough?: number;
  cpu: Point[];
  gpu: Point[];
  requests: RequestWindow[];
  edits: PlanChange[];
};

export type Book = {
  days: Record<string, { sum: Sum; run: Sum; session: string }>;
  generation: Sum;
  end: number;
  start: number;
  last: number;
  running?: string[];
  // Same-session handoff only. The cursor identifies a server stream, never a prompt.
  cursor?: string;
  interrupted?: string[];
  outageFrom?: number;
  pending?: boolean;
  paused?: boolean;
  session?: string;
  legacy?: boolean;
  [deferred]?: Deferred;
  cpuOffset?: number;
  groupDay?: string;
  groupDayTokens?: number;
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
export function snapshotFull(
  entries: readonly {status: string; finished_at?: number | null}[],
  sinceMs: number,
) {
  // The backend retains 50 terminal rows in addition to active requests.
  let recent = 0;
  for (const e of entries) {
    if (e.status !== "running" && (!e.finished_at || e.finished_at * 1000 > sinceMs)) recent++;
  }
  return recent >= 50;
}

export function nextDelay(elapsed: number) {
  return Math.max(100, 3000 - Math.max(0, elapsed));
}

export function meterKey(p: Plan) {
  return [p.mode, p.extra, p.efficiency].join("/");
}

// One entry per immutable archive. Only the open day needs recalculating.
const archive = new WeakMap<Book, Book>();
// Hot reads only need the live day. Materialize the other dates on cold writes.
const hot = new WeakSet<Book>();
function materialize(b: Book) {
  const base = archive.get(b);
  if (base && hot.delete(b)) b.days = { ...base.days, ...b.days };
  archive.delete(b);
}
const cachedTotals = new WeakMap<Book, Map<string, Sum>>();
function accumulate(out: Sum, s: Sum) {
  out.pricedTokens = (out.pricedTokens ?? 0) +
    (s.pricedTokens ?? (s.incomplete ? 0 : s.tokens));
  if (s.seconds || s.missing) {
    const source = s.meter ?? "?";
    out.meter = out.meter && out.meter !== source ? "*" : source;
  }
  out.partialTokens ||= s.partialTokens;
  if (s.estimated) out.estimated = true;
  if (s.genEstimated) out.genEstimated = (out.genEstimated ?? 0) + s.genEstimated;
  for (const k of Object.keys(empty()) as (keyof ReturnType<typeof empty>)[]) {
    if (k === "incomplete") out.incomplete ||= s.incomplete;
    else out[k] += s[k];
  }
}

export function total(b: Book, period: string, session: string, t: number): Sum {
  if (period === "Generation") return b.generation;
  const key = day(t);
  if (period === "Today") return (b.days[key] ?? archive.get(b)?.days[key])?.sum ?? empty();
  const base = archive.get(b);
  const current = day(b.last);
  const include = (d: string) => period !== "Month" || d.slice(0, 7) === key.slice(0, 7);
  const select = (row: Book["days"][string]) =>
    period !== "Session" ? row.sum : row.session === session ? row.run : null;
  const id = [period, session, key.slice(0, 7), current].join("|");
  const cache = base && cachedTotals.get(base);
  let out = cache?.get(id);
  if (!out) {
    out = empty();
    for (const [date, row] of Object.entries((base ?? b).days)) {
      if ((base && date === current) || !include(date)) continue;
      const s = select(row);
      if (s) accumulate(out, s);
    }
    if (base) {
      const map = cache ?? new Map<string, Sum>();
      if (map.size >= 12) map.clear();
      map.set(id, out);
      cachedTotals.set(base, map);
    }
  }
  const result = { ...out };
  if (base && include(current) && b.days[current]) {
    const s = select(b.days[current]);
    if (s) accumulate(result, s);
  }
  return result;
}
export function erase(b: Book, from: string, to: string) {
  materialize(b);
  if (!from || !to || from > to) throw Error("Invalid date range");
  const removed = Object.keys(b.days).some(d => d >= from && d <= to);
  for (const [date, row] of Object.entries(b.days)) {
    if (date >= from && date <= to) {
      delete b.days[date];
      continue;
    }
    if (date <= to) continue;
    for (const s of [row.sum, row.run]) {
      const g = s.crossing;
      if (g && g.first <= to) {
        s.genSeconds = Math.max(0, s.genSeconds - g.seconds);
        s.genCost = Math.max(0, s.genCost - g.cost);
        s.pricedTokens = Math.max(0, (s.pricedTokens ?? 0) - g.tokens);
        s.carriedTokens = Math.max(0, (s.carriedTokens ?? 0) - g.carried);
        if (g.genEstimated) s.genEstimated = Math.max(0, (s.genEstimated ?? 0) - g.genEstimated);
        s.partialTokens = true;
        delete s.crossing;
      } else if (removed && !g && s.carriedTokens) {
        // Old summaries lack a per-group breakdown. Their token price is
        // no longer reliable after removing an earlier day.
        s.pricedTokens = s.genSeconds = s.genCost = s.carriedTokens = 0;
        delete s.genEstimated;
        s.partialTokens = true;
      }
    }
  }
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
// A request can be visible in the API monitor before its first measured
// interval. The stored generation still describes the previous group then.
export function report(previous: Sum, period: string, busy: boolean, pending = false, waiting = false) {
  const active = period === "Generation" && (busy || pending || waiting);
  // A new reply can finish entirely beyond the latest sensor timestamp
  // while a previous group is still pending. Its values must not leak here.
  const sum: Sum = active && (waiting || !pending) ? empty() : previous;
  return {
    sum,
    estimatedReply: period === "Generation" ? !!sum.estimated : !!sum.genEstimated,
    genCost: !active && sum.genSeconds && !sum.incomplete ? sum.genCost : null,
    tokenPrice: active ? null : perThousand(sum),
  };
}

export function sensorEnergy(sum: Sum, sensor: "cpu" | "gpu") {
  const mode = sum.meter?.split("/", 1)[0];
  // A positive reading proves coverage. At zero, only a fully measured
  // interval in a mode requiring this sensor distinguishes it from missing.
  return sum[sensor] > 0 || (sum.seconds > 0 && (mode === sensor || mode === "both"))
    ? sum[sensor] : null;
}

// Split at local minute and request boundaries. Concurrent requests share the same watts.
export function record(
  b: Book,
  p: Plan,
  a: Sample,
  z: Sample,
  session: string,
  requests: RequestWindow[],
  uncertain = false,
  edits: readonly { at: number; before: Plan }[] = [],
  held?: Sample,
) {
  let dt = z.t - a.t;
  let elapsed = a.mono != null && z.mono != null ? z.mono - a.mono : dt;
  if (a.t < b.last || elapsed <= 0) return;
  const sameEpoch = dt > 0 && Math.abs(dt - elapsed) <= 1000 && a.zone === z.zone;
  const freshCpu = z.cpuStamp == null || a.cpuStamp == null || z.cpuStamp > a.cpuStamp;
  // Hold one duplicate without advancing either cursor. A second stale poll
  // is a real outage, not permission to extend the last known wattage.
  if (!freshCpu && !held && sameEpoch && elapsed <= 4000 && p.mode !== "gpu" &&
      a.cpu != null && z.cpu != null) return false;
  const carry = b.session === session && !b.paused && b[deferred]?.through === a.t
    ? b[deferred] : undefined;
  const resetCpu = b.session !== session || b.paused || (!carry && b.last !== a.t);
  const stamped = a.cpuStamp != null && z.cpuStamp != null;
  const anchor = sensorClock(a.t, a.cpuStamp, a.cpuAge ?? 0, resetCpu ? undefined : b.cpuOffset, a.sync);
  const cpuFrom = stamped ? anchor.time : a.t;
  const cpuTo = stamped ? z.cpuStamp! + anchor.offset! : z.t;
  const from = carry ? b.last : a.t;
  const observeCpu = (v: Sample): Point => ({
    at: stamped && v.cpuStamp != null ? v.cpuStamp + anchor.offset! : v.t, watts: v.cpu,
  });
  const sequence = held && held.t > a.t && held.t < z.t ? [a, held, z] : [a, z];
  let cpu = joinPoints(carry?.cpu, [observeCpu(a)]);
  for (let i = 1; i < sequence.length; i++) {
    const next = sequence[i];
    cpu = joinPoints(cpu, packagePoints(observeCpu(sequence[i-1]), observeCpu(next),
      stamped ? next.cpuTrace : undefined, anchor.offset));
  }
  // An aggregate with a different set of contributors cannot be interpolated.
  const changedGpu = sequence.some(s => s.gpuSet !== a.gpuSet);
  const { points: gpu, through } = changedGpu
    ? {points: [], through: z.t}
    : gpuInterval(sequence, from, carry?.gpu);
  const gpuScan = { index: 1, estimated: false };
  if (carry) {
    edits = [...carry.edits, ...edits];
    const seen = new Set(requests.map(q => q.id));
    requests = [...carry.requests.filter(q => !q.id || !seen.has(q.id)), ...requests];
  }
  const usesCpu = p.mode !== "gpu" || edits.some(e=>e.before.mode !== "gpu");
  const validCpu = stamped && freshCpu && a.cpu != null && z.cpu != null &&
    cpuTo - cpuFrom <= 15000 && cpuTo > from && cpuTo >= z.t - 8000;
  // Wait for a real endpoint instead of stretching two seconds of package
  // power across a three-second poll. Keep GPU bends and request boundaries.
  const cut = sameEpoch && dt <= 15000 && elapsed <= 15000
    ? Math.min(validCpu && usesCpu ? cpuTo : z.t, through)
    : z.t;
  delete b[deferred];
  if (sameEpoch && dt <= 15000 && elapsed <= 15000) {
    b.cpuOffset = stamped ? anchor.offset : undefined;
    // GPU-only pricing need not wait for a slower package sample. Preserve
    // the separate CPU boundary for the informational component of the card.
    const cpuThrough = !usesCpu && stamped && (freshCpu || cpuTo === cpuFrom) && a.cpu != null && z.cpu != null &&
      cpuTo < cut && cpuTo >= z.t - 8000 ? Math.max(carry?.cpuThrough ?? from, cpuTo) : undefined;
    if (cut < z.t || (validCpu && cpuTo > cut) || cpuThrough != null) {
      b[deferred] = {
        through: z.t, cpuThrough, cpu: tail(cpu, cut), gpu: tail(gpu, cut),
        requests: requests.filter(q => q.done && q.end > cut),
        edits: edits.filter(edit => edit.at > cut),
      };
    }
  }
  if (from !== a.t || cut !== z.t) {
    elapsed += a.t - from + cut - z.t;
    a = {...a, t:from};
    z = {...z, t:cut};
    dt = cut - from;
  }
  b.session = session;
  b.paused = false;
  // The completion cursor advances after a successful write even across a
  // measurement gap. Keep known tokens, but never invent a price for them.
  function unmeasuredCompletions() {
    let latest: RequestWindow | undefined;
    const seen = new Set<string>();
    for (const q of requests) {
      if (!q.done || q.end > z.t || q.end < q.start || (q.id && seen.has(q.id))) continue;
      if (q.id) seen.add(q.id);
      if (sameEpoch && !q.recovered && q.end <= a.t) continue;
      const row = dayRow(q.end);
      for (const s of [row.sum, row.run]) {
        credit(s, Math.max(0, q.tokens));
        s.partialTokens = true;
      }
      if (!latest || q.end >= latest.end) latest = q;
    }
    if (latest) {
      b.start = Math.floor(latest.start);
      b.end = Math.ceil(latest.end);
      b.generation = { ...empty(), tokens: Math.max(0, latest.tokens), incomplete: true, partialTokens: true };
    }
  }
  const interrupted = new Set(b.interrupted);
  // Preserve the identity of unfinished requests through an energy gap.
  // They may contribute known tokens later, but can never receive a full price.
  function interrupt() {
    b.interrupted = [...new Set([...(b.running ?? []), ...interrupted,
      ...requests.flatMap(q => !q.done && q.id ? [q.id] : [])])];
    const done = new Set(requests.filter(q => q.done).map(q => q.id));
    b.interrupted = b.interrupted.filter(id => !done.has(id));
  }
  // Do not assign power to a skipped or repeated wall-clock interval.
  if (!sameEpoch) {
    unmeasuredCompletions();
    interrupt();
    delete b[deferred];
    b.cpuOffset = undefined;
    if (b.pending) b.generation.incomplete = true;
    b.pending = false;
    b.running = [];
    b.last = z.t;
    const row = b.days[day(z.t)] ??= { sum: empty(), run: empty(), session };
    if (row.session !== session) { row.session = session; row.run = empty(); }
    for (const s of [row.sum, row.run]) {
      s.missing += elapsed / 1000;
      s.partialTokens = true;
    }
    return;
  }
  if (elapsed > 15000 || dt > 15000) {
    delete b[deferred];
    // Only observed baselines can establish a gap. The collector seeds its first one.
    if (!b.last && !b.pending && !requests.length) return;
    unmeasuredCompletions();
    interrupt();
    if (b.pending) b.generation.incomplete = true;
    b.pending = false;
    b.running = [];
    b.last = z.t;
    // Do not fill missing hours with assumed power. Bound work after a clock jump.
    for (let cursor = a.t, n = 0; cursor < z.t && n < 366; n++) {
      const next = new Date(cursor);
      next.setHours(24, 0, 0, 0);
      const end = Math.min(z.t, next.getTime());
      const row = b.days[day(cursor)] ??= { sum: empty(), run: empty(), session };
      if (row.session !== session) { row.session = session; row.run = empty(); }
      for (const s of [row.sum, row.run]) {
        s.missing += (end - cursor) / 1000;
        s.partialTokens = true;
      }
      cursor = end;
    }
    return;
  }
  if (interrupted.size) {
    requests = requests.map(q => q.id && interrupted.has(q.id)
      ? {...q, recovered:true, partial:true} : q);
    const activeIds = new Set(requests.filter(q=>!q.done || q.end>z.t).map(q=>q.id));
    if (!uncertain) b.interrupted = [...interrupted].filter(id => activeIds.has(id));
  }
  const continuing = b.pending && b.end === a.t && b.last === a.t;
  const ids = new Set(requests.map(q => q.id));
  const lost = b.running?.some(id => !ids.has(id));
  if (b.pending && (!continuing || lost || !requests.length))
    b.generation.incomplete = true;
  const prior = new Set(continuing ? b.running : []);
  b.running = requests.filter((q) => (!q.done || q.end > z.t) && q.start < z.t && q.id).map((q) => q.id!);
  b.pending = false;
  b.last = z.t;
  function dayRow(at: number) {
    const row = b.days[day(at)] ??= { sum: empty(), run: empty(), session };
    if (row.session !== session) {
      row.session = session;
      row.run = empty();
    }
    return row;
  }
  function credit(target: Sum, tokens: number) {
    // Migrate old summaries before adding any unpriceable completions.
    target.pricedTokens ??= target.incomplete ? 0 : target.tokens;
    target.tokens += tokens;
  }
  // Complete only the part of the preceding GPU-only window for which a
  // CPU reading has now arrived. Never add it to billed kWh or seconds.
  if (carry?.cpuThrough != null && freshCpu && stamped) {
    const end = Math.min(a.t, cpuTo);
    for (let l = carry.cpuThrough; l < end;) {
      const midnight = new Date(l);
      midnight.setHours(24,0,0,0);
      const r = Math.min(midnight.getTime(), end);
      const wh = integral(cpu, l, r);
      if (wh != null) {
        const row = dayRow(l);
        row.sum.cpu += wh / 1000;
        row.run.cpu += wh / 1000;
        const x = Math.max(l, b.start), y = Math.min(r, b.end);
        if (x < y) b.generation.cpu += (integral(cpu, x, y) ?? 0) / 1000;
      }
      l = r;
    }
  }
  const cuts = new Set([a.t, z.t]);
  for (const edit of edits) if (edit.at > a.t && edit.at < z.t) cuts.add(edit.at);
  if (held && held.t > a.t && held.t < z.t) cuts.add(held.t);
  const instants = new Map<number, number>();
  for (let m = Math.floor(a.t / 60000) * 60000 + 60000; m < z.t; m += 60000)
    cuts.add(m);
  // Coarse clocks may collapse a completion to a single instant. Its tokens
  // are known, but there is no measurable generation interval to price.
  let instant: RequestWindow | undefined;
  // Sweep boundaries once, including bursts much larger than the monitor list.
  const starts = new Map<number, RequestWindow[]>(), ends = new Map<number, RequestWindow[]>();
  function add(map: Map<number, RequestWindow[]>, at: number, q: RequestWindow) {
    cuts.add(at);
    const group = map.get(at);
    if (group) group.push(q);
    else map.set(at, [q]);
  }
  for (const q of requests) {
    // After a prolonged metadata outage the backend may replay completions
    // older than the measured interval. Keep known tokens out of its price.
    if (q.done && q.recovered && q.end <= a.t && q.tokens > 0) {
      if (q.end > b.end) {
        b.start = Math.floor(q.start);
        b.end = Math.ceil(q.end);
        b.generation = { ...empty(), tokens:q.tokens, partialTokens:true, incomplete:true };
      }
      const row = dayRow(q.end);
      for (const target of [row.sum, row.run]) {
        credit(target, q.tokens);
        target.partialTokens = true;
      }
    }
    if (q.end <= a.t || q.start > z.t || q.end < q.start) continue;
    if (q.start === q.end && q.done) {
      const row = dayRow(q.end);
      for (const target of [row.sum, row.run]) {
        credit(target, Math.max(0, q.tokens));
        target.partialTokens = true;
      }
      cuts.add(q.end);
      instants.set(q.end, (instants.get(q.end) ?? 0) + Math.max(0, q.tokens));
      if (!instant || q.end > instant.end) instant = q;
      continue;
    }
    if (q.start === z.t || q.end === q.start) continue;
    add(starts, Math.max(a.t, q.start), q);
    add(ends, Math.min(z.t, q.end), q);
  }
  let active = 0;
  let partial = 0;
  const invalid = (q: RequestWindow) =>
    !!q.partial || (q.start < a.t && !(q.id && prior.has(q.id)));

  const times = [...cuts].sort((x, y) => x - y);
  for (let i = 1; i < times.length; i++) {
    const l = times[i - 1],
      r = times[i],
      secs = ((r - l) / dt) * (elapsed / 1000);
    const row = dayRow(l);
    const plan = edits.find(edit => l < edit.at)?.before ?? p;
    const signature = meterKey(plan);
    const rate = price(plan, l);
    const gpuWh = integral(gpu,l,r,gpuScan);
    const cpuEnd = plan.mode === "gpu" ? Math.min(cpuTo, r) : r;
    const cpuWh = freshCpu && cpuEnd > l ? integral(cpu,l,cpuEnd) : null;
    const gpuKwh = gpuWh == null ? null : gpuWh * (elapsed / dt) / 1000;
    const cpuKwh = cpuWh == null ? null : cpuWh * (elapsed / dt) / 1000;
    const kwh = (plan.mode !== "gpu" && cpuKwh == null) ||
        (plan.mode !== "cpu" && gpuKwh == null) ? null :
      ((plan.mode === "gpu" ? 0 : cpuKwh!) + (plan.mode === "cpu" ? 0 : gpuKwh!) +
        plan.extra * secs / 3600000) * 100 / plan.efficiency;
    const opening = !active && !(l === a.t && continuing);
    for (const q of starts.get(l) ?? []) {
      active++;
      if (invalid(q)) partial++;
    }
    const finishing = ends.get(r) ?? [];
    const targets = [row.sum, row.run];
    if (active) {
      if (opening) {
        b.generation = empty();
        b.start = l;
        b.groupDayTokens = 0;
      }
      if (instants.has(l)) {
        b.generation.tokens += instants.get(l)!;
        b.generation.incomplete = true;
      }
      if (partial || lost) b.generation.incomplete = true;
      b.end = r;
      targets.push(b.generation);
    }
    for (const s of targets) {
      s.meter = s.meter && s.meter !== signature ? "*" : signature;
      if (uncertain || lost || partial) s.partialTokens = true;
      if (plan.mode !== "cpu" && gpuKwh != null && gpuScan.estimated) s.estimated = true;
      if (uncertain && s === b.generation) s.incomplete = true;
      s.cpu += cpuKwh ?? 0;
      s.gpu += gpuKwh ?? 0;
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
        for (const q of finishing)
          if (q.done && q.end === r) {
            if (q.tokens > 0) {
              s.tokens += q.tokens;
              if (q.recovered || q.start >= a.t || (q.id && prior.has(q.id))) {
                const completed = dayRow(r);
                credit(completed.sum, q.tokens);
                credit(completed.run, q.tokens);
                const date = day(r);
                if (b.groupDay !== date) b.groupDayTokens = 0;
                b.groupDay = date;
                b.groupDayTokens = (b.groupDayTokens ?? 0) + q.tokens;
              }
            } else s.incomplete = true;
          }
      }
    }
    // Attribute the union once, on completion. Unfinished or partial windows
    // must not contaminate the denominator of future complete generations.
    if (active) {
      let running = false;
      for (const q of finishing) {
        active--;
        if (invalid(q)) partial--;
        if (!q.done || q.end > r) running = true;
      }
      b.pending = active > 0 || running;
      const g = b.generation;
      if (!b.pending && g.tokens > 0 && !g.incomplete) {
        const closed = dayRow(r);
        const carried = g.tokens - (b.groupDay === day(r) ? b.groupDayTokens ?? 0 : 0);
        for (const target of [closed.sum, closed.run]) {
          target.pricedTokens ??= target.tokens - (g.tokens - carried);
          if (carried > 0) target.carriedTokens = (target.carriedTokens ?? 0) + carried;
          if (day(b.start) !== day(r)) {
            target.crossing = { first: day(b.start), seconds: g.genSeconds,
              cost: g.genCost, tokens: g.tokens, carried };
            if (g.estimated) target.crossing.genEstimated = 1;
          }
          if (g.estimated) target.genEstimated = (target.genEstimated ?? 0) + 1;
          target.genSeconds += g.genSeconds;
          target.genCost += g.genCost;
          target.pricedTokens += g.tokens;
        }
      }
    }
  }
  if (instant && instant.end > b.end && !b.pending) {
    b.start = b.end = instant.end;
    b.generation = { ...empty(), tokens: Math.max(0, instant.tokens), incomplete: true };
  }
  // Integrate with sub-millisecond boundaries, then store v1-compatible dates.
  b.start = Math.floor(b.start);
  b.end = Math.ceil(b.end);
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

export type Disk = { plan: Plan; history: Book; revision: number; changedAt?: number; resetAt?: number; removed?: {from:string;to:string;at:number}[] };
// Empty scope is reserved for reading archives from before account separation.
export function energyKeys(scope = "") {
  const root = scope ? "studio.electricity." + encodeURIComponent(scope) : "studio.electricity";
  return { previousKey: root + ".v1", key: root + ".v2", liveKey: root + ".v2.current" };
}
export const { key, liveKey } = energyKeys();
function checkHistory(h: Book) {
  const sum = (s: Sum) =>
    s &&
    (s.meter === undefined || typeof s.meter === "string") &&
    (s.partialTokens === undefined || typeof s.partialTokens === "boolean") &&
    (s.estimated === undefined || typeof s.estimated === "boolean") &&
    (s.genEstimated === undefined || (Number.isSafeInteger(s.genEstimated) && s.genEstimated >= 0)) &&
    (!s.crossing || (/^\d{4}-\d{2}-\d{2}$/.test(s.crossing.first) &&
      (s.crossing.genEstimated === undefined || (Number.isSafeInteger(s.crossing.genEstimated) &&
        s.crossing.genEstimated >= 0 && s.crossing.genEstimated <= (s.genEstimated ?? 0))) &&
      Number.isSafeInteger(s.crossing.tokens) && s.crossing.tokens >= 0 &&
      s.crossing.tokens <= (s.pricedTokens ?? 0) && Number.isSafeInteger(s.crossing.carried) &&
      s.crossing.carried >= 0 && s.crossing.carried <= (s.carriedTokens ?? 0) &&
      Number.isFinite(s.crossing.cost) && s.crossing.cost >= 0 && s.crossing.cost <= s.genCost &&
      Number.isFinite(s.crossing.seconds) && s.crossing.seconds > 0 && s.crossing.seconds <= s.genSeconds)) &&
    (s.pricedTokens === undefined ||
      (Number.isSafeInteger(s.pricedTokens) &&
        s.pricedTokens >= 0 &&
        Number.isSafeInteger(s.carriedTokens ?? 0) &&
        (s.carriedTokens ?? 0) >= 0 &&
        (s.carriedTokens ?? 0) <= s.pricedTokens &&
        s.pricedTokens <= s.tokens + (s.carriedTokens ?? 0))) &&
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
  scope = "",
) {
  const { previousKey, key, liveKey } = energyKeys(scope);
  let cached: Disk | undefined,
    baseline: string | null = null;
  // Invalidate before changing the archive. A crash or quota error leaves a
  // missing marker, which always falls back to checking the full v1 record.
  const markerKey = key + ".revision";
  let marker: string | null = null;
  let upgrading = false;
  function current() {
    const stored = storage.getItem(markerKey);
    return marker != null && stored === marker
      ? true
      : storage.getItem(key) === baseline;
  }
  function mark() {
    const token = crypto.randomUUID();
    try {
      storage.setItem(markerKey, token);
      marker = token;
    } catch {
      // The committed checkpoint remains authoritative without this cache hint.
      marker = null;
    }
  }
  function read(refresh = true, openDate?: string): Disk {
    const stored = storage.getItem(markerKey);
    if (refresh || !cached || !stored || stored !== marker) {
      const current = storage.getItem(key);
      const raw = current ?? storage.getItem(previousKey);
      upgrading = current === null && raw !== null;
      const d: Disk =
        raw === null
          ? { plan: initial, history: book(), revision: 0 }
          : JSON.parse(raw);
      if (!valid(d.plan) || !Number.isSafeInteger(d.revision) || d.revision < 0)
        throw Error("Invalid energy settings");
      checkHistory(d.history);
      cached = d;
      baseline = current;
      marker = stored;
    }
    const base = cached!;
    const delta = storage.getItem(upgrading ? previousKey + ".current" : liveKey);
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
    const single = openDate != null && day(live.history.last) === openDate &&
      Object.hasOwn(live.history.days, openDate);
    const result = {
      ...base,
      history: {
        ...live.history,
        days: single ? live.history.days : { ...base.history.days, ...live.history.days },
      },
    };
    if (single) hot.add(result.history);
    archive.set(result.history, base.history);
    return result;
  }
  // An older build validates pricedTokens <= tokens for each day. Retain all
  // energy and token totals, excluding only unrepresentable price aggregates.
  function rollbackSnapshot(d: Disk) {
    const raw = JSON.stringify(d, (_name, value) => {
      if (!value || typeof value !== "object" || !(value.pricedTokens > value.tokens))
        return value;
      const { crossing, ...s } = value;
      s.pricedTokens = crossing ? s.pricedTokens - crossing.tokens : 0;
      s.genCost = crossing ? Math.max(0, s.genCost - crossing.cost) : 0;
      s.genSeconds = crossing ? Math.max(0, s.genSeconds - crossing.seconds) : 0;
      if (s.genEstimated)
        s.genEstimated = crossing ? Math.max(0, s.genEstimated - (crossing.genEstimated ?? 0)) : 0;
      s.carriedTokens = 0;
      s.partialTokens = true;
      return s;
    });
    storage.setItem(previousKey, raw);
    storage.removeItem(previousKey + ".current");
  }
  function checkpoint(d: Disk) {
    materialize(d.history);
    const next = { ...d, revision: d.revision + 1 };
    checkHistory(next.history);
    const raw = JSON.stringify(next);
    if (cached && (cached.revision !== d.revision || !current())) throw Error("revision");
    storage.removeItem(markerKey);
    marker = null;
    storage.setItem(key, raw);
    cached = next;
    baseline = raw;
    const migrated = upgrading;
    upgrading = false;
    mark();
    storage.removeItem(liveKey);
    if (migrated) { try { rollbackSnapshot(next); } catch { /* primary migration committed */ } }
    return next;
  }
  function append(d: Disk, previous: number) {
    const h = d.history,
      date = day(h.last);
    if (
      !cached ||
      cached.revision !== d.revision ||
      !current()
    )
      throw Error("revision");
    const old = storage.getItem(liveKey);
    if (
      upgrading ||
      !h.days[date] ||
      date !== day(previous) ||
      (old && day(JSON.parse(old).history.last) !== date)
    )
      return checkpoint(d);
    archive.set(h, cached.history);
    const history = { ...h, days: { [date]: h.days[date] } };
    checkHistory(history);
    storage.setItem(liveKey, JSON.stringify({ revision: d.revision, history }));
    if (!marker) mark();
    return d;
  }
  return { read, checkpoint, append, rollbackSnapshot };
}

/** A suspended page must not hold the sampler lock while another tab can run. */
export function samplerLifecycle(doc: EventTarget, win: EventTarget, start: () => () => void) {
  let stop: (() => void) | undefined;
  const resume = () => { stop ??= start(); };
  const suspend = () => {
    stop?.();
    stop = undefined;
  };
  doc.addEventListener("freeze", suspend);
  doc.addEventListener("resume", resume);
  win.addEventListener("pagehide", suspend);
  win.addEventListener("pageshow", resume);
  resume();
  return () => {
    suspend();
    doc.removeEventListener("freeze", suspend);
    doc.removeEventListener("resume", resume);
    win.removeEventListener("pagehide", suspend);
    win.removeEventListener("pageshow", resume);
  };
}
