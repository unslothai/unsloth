// SPDX-License-Identifier: AGPL-3.0-only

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

// Anchor a sensor once. Response jitter changes the visible end of a chart,
// never the distance between two hardware observations.
export function sensorClock(now: number, stamp: number | null | undefined, age: number, prior?: number) {
  if (stamp == null) return { time: now - age, offset: undefined };
  const offset = prior ?? now - age - stamp;
  return { time: stamp + offset, offset };
}
export type Point = { at: number; watts: number | null };
type GpuReading = { t: number; gpu: number | null; gpuTrace?: [number, number][] };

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
export function gpuInterval(sequence: GpuReading[], from: number, carry?: Point[]) {
  return gpuHistory(sequence, from) ?? {
    through: sequence[sequence.length - 1].t,
    points: joinPoints(carry, sequence.map(v => ({ at: v.t, watts: v.gpu }))),
  };
}

// Driver timestamps are translated once in the collector. Only replace a
// complete interval, including any tail left by the slower CPU clock.
function gpuHistory(sequence: GpuReading[], from: number) {
  const end = sequence[sequence.length - 1];
  const trace = end.gpuTrace;
  if (!Array.isArray(trace) || trace.length < 2 || trace.length > 512 ||
      sequence.some(v => v.gpu == null)) return null;
  let previous = -Infinity;
  const points: Point[] = [];
  for (const pair of trace) {
    if (!Array.isArray(pair) || pair.length !== 2) return null;
    const [at, watts] = pair;
    if (!Number.isFinite(at) || !Number.isFinite(watts) || watts < 0 ||
        at <= previous || at > end.t + 500) return null;
    if (at <= from) points.length = 0;
    else if (!points.length || at - previous > 500) return null;
    previous = at;
    points.push({at, watts});
    if (at >= end.t) break;
  }
  if (previous <= from || end.t - previous > 500) return null;
  // Retain a fallback for the unsettled tail if the driver disappears.
  // Durable request boundaries use integer milliseconds. A fractional cut
  // would disagree with the rounded group end and reopen a running request.
  const through = Math.floor(Math.min(previous, end.t));
  if (through <= from) return null;
  if (previous < end.t) points.push({at:end.t, watts:end.gpu});
  return {points, through};
}

export function integral(points: Point[], left: number, right: number, scan?: { index: number }) {
  let wh = 0, cursor = left;
  for (let i = scan?.index ?? 1; i < points.length && cursor < right; i++) {
    if (scan) scan.index = i;
    const a = points[i-1], b = points[i];
    if (b.at <= cursor) continue;
    if (a.at > cursor) return null;
    const value = clippedWh(a.at, b.at, a.watts, b.watts, cursor, right);
    if (value == null) return null;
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
