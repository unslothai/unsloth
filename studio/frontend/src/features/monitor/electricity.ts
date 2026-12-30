// SPDX-License-Identifier: AGPL-3.0-only
import { book, day, empty, energyKeys, hhmm, initial, pad, valid } from "./energy-state.ts";
import type { Point } from "./sensor-energy.ts";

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
export { book, day, empty, energyKeys, initial, valid };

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
export function meterKey(p: Plan) {
  return [p.mode, p.extra, p.efficiency].join("/");
}

// One entry per immutable archive. Only the open day needs recalculating.
export const archive = new WeakMap<Book, Book>();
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
