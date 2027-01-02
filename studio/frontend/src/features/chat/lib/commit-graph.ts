// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Locale } from "@/i18n";

export type GraphEdge = {
  from: number;
  to: number;
  part: "top" | "bottom" | "whole";
  color: number;
};
export type GraphRow = { lane: number; color: number; edges: GraphEdge[] };

export function commitGraph(
  commits: readonly { sha: string; parents: readonly string[] }[],
): { rows: GraphRow[]; lanes: number } {
  const open: ({ sha: string; color: number } | undefined)[] = [];
  let colors = 0;
  let lanes = 1;
  const free = () => {
    const gap = open.findIndex((lane) => !lane);
    return gap < 0 ? open.length : gap;
  };
  const rows = commits.map(({ sha, parents }) => {
    const waiting = open.findIndex((lane) => lane?.sha === sha);
    const lane = waiting < 0 ? free() : waiting;
    const color = open[lane]?.color ?? colors++;
    const edges: GraphEdge[] = [];
    open.forEach((other, from) => {
      if (!other) return;
      const ends = other.sha === sha;
      edges.push({
        from,
        to: ends ? lane : from,
        part: ends ? "top" : "whole",
        color: other.color,
      });
      if (ends) open[from] = undefined;
    });
    parents.forEach((parent, index) => {
      let to = lane;
      if (index === 0) open[lane] = { sha: parent, color };
      else {
        to = open.findIndex((other) => other?.sha === parent);
        if (to < 0) {
          to = free();
          open[to] = { sha: parent, color: colors++ };
        }
      }
      edges.push({
        from: lane,
        to,
        part: "bottom",
        color: open[to]?.color ?? color,
      });
    });
    while (open.length && !open.at(-1)) open.pop();
    lanes = Math.max(lanes, lane + 1, open.length);
    return { lane, color, edges };
  });
  return { rows, lanes };
}

/** Minutes, in steps: as long as this stays the same, a commit's date reads the same. */
export function ageStep(at: number, now = Date.now()): number {
  const minutes = Math.max(0, Math.floor((now - at) / 60_000));
  const unit = minutes < 60 ? 1 : minutes < 24 * 60 ? 60 : 24 * 60;
  return Math.floor(minutes / unit) * unit;
}

export function shortDate(
  locale: Locale,
  at: number,
  now = Date.now(),
): string {
  const minutes = Math.max(1, Math.floor((now - at) / 60_000));
  const amount = (value: number, unit: string) =>
    new Intl.NumberFormat(locale, {
      style: "unit",
      unit,
      unitDisplay: "narrow",
    }).format(value);
  if (minutes < 60) return amount(minutes, "minute");
  if (minutes < 24 * 60) return amount(Math.floor(minutes / 60), "hour");
  if (minutes < 7 * 24 * 60)
    return amount(Math.floor(minutes / (24 * 60)), "day");
  const date = new Date(at);
  return new Intl.DateTimeFormat(locale, {
    month: "short",
    day: "numeric",
    year:
      date.getFullYear() === new Date(now).getFullYear()
        ? undefined
        : "numeric",
  }).format(date);
}
