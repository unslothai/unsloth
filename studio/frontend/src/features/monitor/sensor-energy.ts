// SPDX-License-Identifier: AGPL-3.0-only

// Older backends omit the age. Reject expired publications consistently
// when the server exposes the age of the package measurement.
export function freshPackage(age: number | null | undefined) {
  return age == null || (age >= 0 && age <= 8000);
}

export function clippedWh(a: number, b: number, x: number | null | undefined,
  y: number | null | undefined, start: number, end = b) {
  if (x == null || y == null || !Number.isFinite(x) || !Number.isFinite(y) ||
      x < 0 || y < 0 || b <= a || b <= start || b - a > 15000) return null;
  const left = Math.max(a, start);
  const right = Math.min(b, end);
  if (right <= left) return null;
  const w = x + (y - x) * ((left - a) / (b - a));
  const last = right === b ? y : x + (y - x) * ((right - a) / (b - a));
  return ((w + last) / 2) * (right - left) / 3600000;
}

/** Best available estimate for converting a server epoch to the display clock. */
export function sensorOffset(sync?: ClockSync): number | undefined {
  return sync && sync.latency < 500 && Number.isFinite(sync.offset) ? Math.round(sync.offset) : undefined;
}

// Anchor a sensor once. Response jitter changes the visible end of a chart,
// never the distance between two hardware observations.
export function sensorClock(now: number, stamp: number | null | undefined, age: number, prior?: number, sync?: ClockSync) {
  if (stamp == null) return { time: now - age, offset: undefined };
  // LHM and NVML use the same server epoch. Arrival time includes transport delay.
  // Keep the legacy anchor for servers without a reliable clock observation.
  const offset = prior ?? sensorOffset(sync) ?? (now - age - stamp);
  return { time: stamp + offset, offset };
}
// estimated describes only the preceding edge, so a nearby measured burst
// can still be priced normally even if the poll contains a driver outage.
export type Point = { at: number; watts: number | null; estimated?: true };
type GpuReading = { t: number; sampledAt?: number; gpu: number | null; gpuTrace?: [number, number][]; traceOffset?: number };

// The server already converts NVML timestamps to milliseconds. Shift the epoch once.
export function translateGpuTrace(history: unknown, offset?: number): [number, number][] | undefined {
  if (offset == null || !Number.isFinite(offset) || !Array.isArray(history) ||
      history.length < 2 || history.length > 512) return;
  const trace: [number, number][] = [];
  for (const pair of history) {
    if (!Array.isArray(pair) || pair.length !== 2) return;
    const [at, watts] = pair;
    if (!Number.isFinite(at) || !Number.isFinite(watts) || watts < 0) return;
    trace.push([at + offset, watts]);
  }
  return trace;
}

// The driver may stop between the last timestamp and the poll. In that case
// the previous tail plus the next measured endpoint still cover the interval.
export function gpuInterval(sequence: GpuReading[], from: number, carry?: Point[], hadHistory = false) {
  const measured = gpuHistory(sequence, from, carry, hadHistory);
  if (measured) return measured;
  const points = joinPoints(carry, sequence.map(v => ({ at: v.sampledAt ?? v.t, watts: v.gpu })));
  const end = sequence[sequence.length - 1];
  if (hadHistory) {
    for (let i = 1; i < points.length; i++) {
      if (points[i].at > from && points[i].at - points[i-1].at > 500)
        points[i] = { ...points[i], estimated:true };
    }
  }
  return { through: Math.max(from, end.sampledAt ?? end.t), points };
}

// Driver timestamps are translated once in the collector. Only replace a
// complete interval, including any tail left by the slower CPU clock.
function gpuHistory(sequence: GpuReading[], from: number, carry: Point[] | undefined, hadHistory: boolean) {
  const end = sequence[sequence.length - 1];
  const trace = end.gpuTrace;
  if (!Array.isArray(trace) || trace.length < 2 || trace.length > 512) return null;
  const recovering = sequence.some(v => v.gpu == null);
  let previous = -Infinity;
  let retained = 0;
  // The previous poll is also a measured point when a gap straddles the
  // left edge. The backend uses that endpoint if no older tail was held.
  const prefix = carry?.length ? carry : [{ at: sequence[0].sampledAt ?? sequence[0].t, watts: sequence[0].gpu }];
  const points: Point[] = [];
  for (const pair of trace) {
    if (!Array.isArray(pair) || pair.length !== 2) return null;
    const at = pair[0] - (end.traceOffset ?? 0), watts = pair[1];
    if (!Number.isFinite(pair[0]) || !Number.isFinite(at) || !Number.isFinite(watts) || watts < 0 ||
        at <= previous || at > end.t + 500) return null;
    // Validate the entire ring, even if the poll ends between its last knots.
    if (previous >= end.t) {
      previous = at;
      continue;
    }
    // An absent point-in-time reading is recoverable only from the same
    // device's uninterrupted driver ring. Never extrapolate across a hole.
    if (recovering && at > from && at - previous > 500) return null;
    if (at <= from) points.length = 0;
    else if (!points.length) {
      // The NVML ring may have rolled past the previous boundary.
      // Keep the prefix at the seam. A missing device still breaks the curve.
      for (const point of prefix) {
        if (point.at >= at) break;
        if (point.watts == null) return null;
        points.push(point);
      }
      if (!points.length || points[0].at > from) return null;
      previous = points[points.length - 1].at;
    }
    // The CPU clock can lag long enough for a subsequent overlapping ring
    // to have a hole where the previous one measured a burst. Merge only
    // inside gaps, keeping a single forward cursor over the unsettled tail.
    if (at > from && at - previous > 500) {
      while (retained < prefix.length && prefix[retained].at < at) {
        const knot = prefix[retained++];
        if (knot.at <= previous) continue;
        if (knot.watts == null) return null;
        points.push(knot.at - previous > 500
          ? { at: knot.at, watts: knot.watts, estimated: true }
          : { at: knot.at, watts: knot.watts });
        previous = knot.at;
      }
    }
    points.push(at > from && at - previous > 500 ? { at, watts, estimated: true } : { at, watts });
    previous = at;
  }
  // A delayed ring can close a pending interval without advancing
  // beyond the previous HTTP response.
  // The legacy browser meter also holds full CPU-delayed curves. A shorter
  // replay must never replace their measured suffix.
  if (previous <= (hadHistory ? from : sequence[0].t)) return null;
  const endpoint = end.sampledAt ?? end.t;
  if (recovering && (endpoint - previous > 500 || !points.length || points[0].at > from)) return null;
  // An old last knot still measures the prefix. Estimate just the trailing
  // hole from the last driver sample to the current measured power.
  if (endpoint - previous > 500) {
    points.push({ at: endpoint, watts: end.gpu, estimated: true });
    return { points, through: endpoint };
  }
  // Retain a fallback for the unsettled tail if the driver disappears.
  // Durable request boundaries use integer milliseconds. A fractional cut
  // would disagree with the rounded group end and reopen a running request.
  const through = Math.floor(Math.min(previous, end.t));
  if (through <= from) return null;
  if (previous < endpoint) points.push({at:endpoint, watts:end.gpu});
  return {points, through};
}

export function integral(points: Point[], left: number, right: number, scan?: { index: number; estimated?: boolean }) {
  if (scan) scan.estimated = false;
  let wh = 0, cursor = left;
  for (let i = scan?.index ?? 1; i < points.length && cursor < right; i++) {
    if (scan) scan.index = i;
    const a = points[i-1], b = points[i];
    if (b.at <= cursor) continue;
    if (a.at > cursor) return null;
    const value = clippedWh(a.at, b.at, a.watts, b.watts, cursor, right);
    if (value == null) return null;
    if (scan && b.estimated) scan.estimated = true;
    wh += value;
    cursor = Math.min(right, b.at);
  }
  return cursor === right ? wh : null;
}

export function tail(points: Point[], end: number) {
  const i = points.findIndex(p => p.at > end);
  return i < 0 ? [] : points.slice(Math.max(0, i - 1));
}

export function joinPoints(prev: Point[] | undefined, points: Point[]) {
  const all = prev?.slice() ?? [];
  for (const point of points) {
    if (!all.length || point.at > all[all.length-1].at) all.push(point);
  }
  return all;
}

// Prefer a lower-latency time anchor. A slow metadata request must never
// permanently shift sensor history outside its freshness tolerance.
export type ClockSync = { offset: number; latency: number; observedOffset?: number };
export function syncClock(prior: ClockSync | undefined, received: number, latency: number, server: number) {
  const offset = received - latency / 2 - server;
  const delta = prior ? Math.abs(offset - prior.offset) : 0;
  const jump = delta > 2000 && latency < 1000 && (prior?.latency ?? 0) < 1000;
  if (!prior || jump || (latency < prior.latency && delta > 10)) {
    return { offset, latency, jump, observedOffset: offset };
  }
  return { offset: prior.offset, latency: Math.min(prior.latency, latency), jump: false,
    observedOffset: latency < 500 ? offset : undefined };
}

// Keep the published endpoints, inserting only real intermediate package readings.
// History uses the same server clock as the CPU stamp (including on a remote host).
export function packagePoints(x: Point, y: Point, history?: [number, number][], offset = 0): Point[] {
  const endpoints = [x, y];
  if (!Array.isArray(history) || history.length > 32 || x.watts == null) return endpoints;
  const points = [x];
  for (const pair of history) {
    if (!Array.isArray(pair) || pair.length !== 2) return endpoints;
    const at = pair[0] + offset;
    const watts = pair[1];
    if (!Number.isFinite(at) || !Number.isFinite(watts) || watts < 0) return endpoints;
    if (at <= x.at || at >= y.at) continue;
    const elapsed = at - points[points.length - 1].at;
    if (elapsed <= 0) return endpoints;
    // A failed endpoint must not erase the already published CPU prefix.
    // Stop at the first hole, as with the server's 3 s package limit.
    if (y.watts == null && elapsed > 3000) break;
    points.push({ at, watts });
  }
  points.push(y);
  return points;
}
