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