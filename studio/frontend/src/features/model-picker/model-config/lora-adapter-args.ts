// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** LoRA adapter GGUFs attached to a llama.cpp base through its extra llama-server arguments. */

const SCALE = /^-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$/;

export interface AttachedLoraAdapter {
  path: string;
  /** null for a plain --lora, which llama.cpp applies at scale 1. */
  scale: number | null;
  /** Index of the flag token and how many tokens the entry spans. */
  start: number;
  length: number;
}

function splitScaled(value: string): { path: string; scale: number | null } {
  // FNAME:SCALE; the last colon, so a Windows drive letter stays part of the path.
  const colon = value.lastIndexOf(":");
  if (colon > 0) {
    const tail = value.slice(colon + 1);
    if (SCALE.test(tail)) {
      return { path: value.slice(0, colon), scale: Number(tail) };
    }
  }
  return { path: value, scale: null };
}

/** Every --lora / --lora-scaled entry, in argument order. Comma lists name one adapter each. */
export function attachedLoraAdapters(
  tokens: readonly string[] | null | undefined,
): AttachedLoraAdapter[] {
  const found: AttachedLoraAdapter[] = [];
  if (!tokens) {
    return found;
  }
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    let flag = token;
    let value: string | undefined;
    let length = 2;
    const eq = token.indexOf("=");
    if (token.startsWith("--") && eq > 0) {
      flag = token.slice(0, eq);
      value = token.slice(eq + 1);
      length = 1;
    } else {
      value = tokens[i + 1];
    }
    if (flag !== "--lora" && flag !== "--lora-scaled") {
      continue;
    }
    if (
      value === undefined ||
      value === "" ||
      (length === 2 && value.startsWith("-"))
    ) {
      continue;
    }
    if (flag === "--lora") {
      for (const part of value.split(",")) {
        if (part) {
          found.push({ path: part, scale: null, start: i, length });
        }
      }
    } else {
      let scale: number | null = null;
      let path = value;
      // Legacy two-token form: --lora-scaled FNAME SCALE.
      if (
        length === 2 &&
        tokens[i + 2] !== undefined &&
        SCALE.test(tokens[i + 2]) &&
        splitScaled(value).scale === null
      ) {
        scale = Number(tokens[i + 2]);
        length = 3;
      } else {
        ({ path, scale } = splitScaled(value));
      }
      found.push({ path, scale, start: i, length });
    }
    i += length - 1;
  }
  return found;
}

/** Appends `--lora PATH`, unless that adapter is attached already. */
export function withLoraAdapter(
  tokens: readonly string[] | null | undefined,
  path: string,
): string[] {
  const current = [...(tokens ?? [])];
  const trimmed = path.trim();
  if (
    !trimmed ||
    attachedLoraAdapters(current).some((a) => a.path === trimmed)
  ) {
    return current;
  }
  return [...current, "--lora", trimmed];
}

/** Drops every entry that attaches PATH; null when nothing is left, as the settings store it. */
export function withoutLoraAdapter(
  tokens: readonly string[] | null | undefined,
  path: string,
): string[] | null {
  const current = [...(tokens ?? [])];
  const drop = new Set<number>();
  const keepFromList = new Map<number, string>();
  for (const adapter of attachedLoraAdapters(current)) {
    if (adapter.path !== path) {
      continue;
    }
    const flag = current[adapter.start];
    const value =
      adapter.length === 1
        ? flag.slice(flag.indexOf("=") + 1)
        : current[adapter.start + 1];
    const isList =
      (flag === "--lora" || flag.startsWith("--lora=")) && value.includes(",");
    if (isList) {
      const rest = value.split(",").filter((part) => part && part !== path);
      if (rest.length > 0) {
        keepFromList.set(adapter.start, rest.join(","));
        continue;
      }
    }
    for (let k = 0; k < adapter.length; k++) {
      drop.add(adapter.start + k);
    }
  }
  const next: string[] = [];
  for (let i = 0; i < current.length; i++) {
    if (drop.has(i)) {
      continue;
    }
    const rest = keepFromList.get(i);
    if (rest !== undefined) {
      if (current[i].startsWith("--lora=")) {
        next.push(`--lora=${rest}`);
      } else {
        next.push(current[i], rest);
        i += 1;
      }
      continue;
    }
    next.push(current[i]);
  }
  return next.length > 0 ? next : null;
}

/** The adapter's file name without .gguf, for chips and the composer indicator. */
export function loraAdapterLabel(path: string): string {
  const name = path.split(/[\\/]/).filter(Boolean).at(-1) ?? path;
  return name.replace(/\.gguf$/i, "");
}

export interface LoraAdapterChoice {
  path: string;
  label: string;
  baseModel: string | null;
}

/** LoRA adapter GGUFs a trained or exported row carries, newest first, one per file. */
export function loraAdapterChoices(
  rows: readonly {
    name: string;
    baseModel?: string | null;
    ggufAdapter?: string | null;
  }[],
): LoraAdapterChoice[] {
  const seen = new Set<string>();
  const choices: LoraAdapterChoice[] = [];
  for (const row of rows) {
    const path = row.ggufAdapter;
    if (!path || seen.has(path)) {
      continue;
    }
    seen.add(path);
    choices.push({
      path,
      label: `${row.name} (${loraAdapterLabel(path)})`,
      baseModel:
        row.baseModel && row.baseModel !== "Unknown base model"
          ? row.baseModel
          : null,
    });
  }
  return choices;
}
