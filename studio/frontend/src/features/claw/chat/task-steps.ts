// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ClawRun } from "../types";

const TITLE_CHARS = 90;

function plain(text: string): string[] {
  return text
    .replace(/```[^\n]*/g, "")
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/^\s*(?:#{1,6}|>|[-*+]|\d+[.)])\s+/gm, "")
    .replace(/\*\*|__|`/g, "")
    .split("\n")
    .map((line) => line.replace(/\s+/g, " ").trim())
    .filter(Boolean);
}

export const oneLine = (text: string | null | undefined): string => plain(text ?? "").join(" ");

function cutAt(line: string): number {
  const space = line.lastIndexOf(" ", TITLE_CHARS);
  return space > TITLE_CHARS / 2 ? space : TITLE_CHARS;
}

/** A message as a short title and what is left of it. */
export function headline(text: string | null | undefined): { title: string; rest: string } {
  const [first = "", ...more] = plain(text ?? "");
  const sentence = new RegExp(`^(.{8,${TITLE_CHARS}}?)(?:\\. |([!?]) |([。！？]))(.+)$`).exec(first);
  if (sentence) {
    return { title: sentence[1] + (sentence[2] ?? sentence[3] ?? ""), rest: [sentence[4], ...more].join(" ") };
  }
  if (first.length <= TITLE_CHARS) return { title: first.replace(/\.$/, ""), rest: more.join(" ") };
  const cut = cutAt(first);
  return { title: `${first.slice(0, cut)}…`, rest: [first.slice(cut).trim(), ...more].join(" ") };
}

export function shorten(text: string | null | undefined): string {
  const line = oneLine(text);
  return line.length <= TITLE_CHARS ? line : `${line.slice(0, cutAt(line))}…`;
}

export interface RunStep {
  run: ClawRun;
  count: number;
}

const quiet = ({ status, outcome }: ClawRun) => status === "succeeded" && outcome !== "finding";

/** Oldest first, with runs in a row that had nothing to tell as one step. */
export function runSteps(newestFirst: readonly ClawRun[]): RunStep[] {
  const steps: RunStep[] = [];
  for (const run of [...newestFirst].reverse()) {
    const last = steps.at(-1);
    if (last && quiet(run) && quiet(last.run) && last.run.outcome === run.outcome) {
      last.run = run;
      last.count += 1;
    } else {
      steps.push({ run, count: 1 });
    }
  }
  return steps;
}
