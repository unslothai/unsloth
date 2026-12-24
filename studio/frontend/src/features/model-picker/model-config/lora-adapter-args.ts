// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const SCALE = /^-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$/;

/** Example path in the server's own form: the file is read on that host. */
export function loraAdapterPathPlaceholder(deviceType: string): string {
  return deviceType === "windows"
    ? "C:\\path\\to\\adapter-lora.gguf"
    : "/path/to/adapter-lora.gguf";
}

export interface AttachedLoraAdapter {
  path: string;
  scale: number | null;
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
      if (
        length === 2 &&
        tokens[i + 2] !== undefined &&
        SCALE.test(tokens[i + 2]) &&
        splitScaled(value).scale === null
      ) {
        length = 3;
        found.push({
          path: value,
          scale: Number(tokens[i + 2]),
          start: i,
          length,
        });
      } else {
        for (const part of value.split(",")) {
          if (part) {
            found.push({ ...splitScaled(part), start: i, length });
          }
        }
      }
    }
    i += length - 1;
  }
  return found;
}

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

/** Returns null when nothing is left, as the settings store it. */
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
    if (adapter.length < 3 && value.includes(",")) {
      const scaled = flag.startsWith("--lora-scaled");
      const rest = value
        .split(",")
        .filter(
          (part) => part && (scaled ? splitScaled(part).path : part) !== path,
        );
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
      const eq = current[i].indexOf("=");
      if (eq > 0) {
        next.push(`${current[i].slice(0, eq)}=${rest}`);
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

export function loraAdapterLabel(path: string): string {
  const name = path.split(/[\\/]/).filter(Boolean).at(-1) ?? path;
  return name.replace(/\.gguf$/i, "");
}

export interface LoraAdapterChoice {
  path: string;
  label: string;
  baseModel: string | null;
}

/** Hub downloads as scan rows. The name keeps the file's folder: a repo can hold a/adapter.gguf and b/adapter.gguf. */
export function downloadedLoraRows(
  adapters: readonly { repo_id: string; filename: string; path: string }[],
) {
  return adapters.map(({ repo_id, filename, path }) => ({
    name: [repo_id, ...filename.split("/").slice(0, -1)].join("/"),
    ggufAdapter: path,
  }));
}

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

/** llama.cpp splits a --lora-scaled entry on every ':' (common/arg.cpp), so a drive-lettered path can't carry a scale. */
export function loraScaleSupported(path: string): boolean {
  return !path.includes(":");
}

/** Re-attaches PATH: --lora at scale 1, --lora-scaled PATH:SCALE otherwise. */
export function withLoraScale(
  tokens: readonly string[] | null | undefined,
  path: string,
  scale: number,
): string[] {
  const trimmed = path.trim();
  if (!trimmed) {
    return [...(tokens ?? [])];
  }
  const rest = withoutLoraAdapter(tokens, trimmed) ?? [];
  if (scale === 1 || !loraScaleSupported(trimmed)) {
    return [...rest, "--lora", trimmed];
  }
  return [...rest, "--lora-scaled", `${trimmed}:${scale}`];
}

/** Repo or file name reduced to the model it was trained from, for matching an adapter to the loaded base. */
export function loraBaseKey(id: string | null | undefined): string | null {
  if (!id) {
    return null;
  }
  const name = id.split(/[\\/]/).filter(Boolean).at(-1);
  if (!name) {
    return null;
  }
  const key = name
    .toLowerCase()
    .replace(/:[^:]*$/, "")
    .replace(/\.gguf$/, "")
    .replace(/-gguf$/, "")
    .replace(/-(?:unsloth-)?bnb-4bit$/, "")
    .replace(/-unsloth$/, "");
  return key || null;
}

export function splitLoraChoicesByBase(
  choices: readonly LoraAdapterChoice[],
  targetId: string | null | undefined,
): { matching: LoraAdapterChoice[]; other: LoraAdapterChoice[] } {
  const base = loraBaseKey(targetId);
  const matching: LoraAdapterChoice[] = [];
  const other: LoraAdapterChoice[] = [];
  for (const choice of choices) {
    if (base && loraBaseKey(choice.baseModel) === base) {
      matching.push(choice);
    } else {
      other.push(choice);
    }
  }
  return { matching, other };
}

/** Order-free identity of the adapters a set of args loads, scale included. */
export function loraArgsSignature(tokens: readonly string[] | null | undefined): string {
  return attachedLoraAdapters(tokens)
    .map((a) => `${a.path}\u0000${a.scale ?? 1}`)
    .sort()
    .join("\n");
}

/** Rewrites the adapters ENTRIES name so each is attached at its scale when enabled and absent when not. */
export function withLoraCollection(
  tokens: readonly string[] | null | undefined,
  entries: readonly { path: string; scale: number; enabled: boolean }[],
): string[] | null {
  let next: string[] = [...(tokens ?? [])];
  for (const entry of entries) {
    next = withoutLoraAdapter(next, entry.path) ?? [];
  }
  for (const entry of entries) {
    if (entry.enabled) {
      next = withLoraScale(next, entry.path, entry.scale);
    }
  }
  return next.length > 0 ? next : null;
}
