// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A GGUF model's own sd.cpp arguments, typed as one line and kept per model in this browser. */

export const SD_CPP_ARGS_LABEL = "sd.cpp arguments";

export const SD_CPP_ARGS_HINT =
  "Extra stable-diffusion.cpp flags for this model on the native engine, for example --backend diffusion=vulkan0,te=cpu,vae=cpu --params-backend diffusion=vulkan0,te=cpu,vae=cpu --max-vram vulkan0=4, or --backend cpu --threads 8. They go after Studio's own flags and replace Studio's copy of each flag they name, so they win. Saved for this model only. Model files, the server address and per-picture settings (size, steps, seed, sampler) stay with Studio. Applies on the next load (Reapply).";

export const SD_CPP_ARGS_PLACEHOLDER = "--backend diffusion=vulkan0,te=cpu,vae=cpu --max-vram vulkan0=4";

const KEY = "unsloth:images:sd-cpp-args-by-model";

/** Splits on spaces; "double" or 'single' quotes keep a value with spaces in one token. */
export function splitSdCppArgs(text: string): string[] {
  const out: string[] = [];
  let token = "";
  let quote: '"' | "'" | null = null;
  let started = false;
  for (const ch of text) {
    if (quote) {
      if (ch === quote) quote = null;
      else token += ch;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
      started = true;
    } else if (/\s/.test(ch)) {
      if (started) out.push(token);
      token = "";
      started = false;
    } else {
      token += ch;
      started = true;
    }
  }
  if (started) out.push(token);
  return out;
}

export function joinSdCppArgs(args: readonly string[] | null | undefined): string {
  return (args ?? []).map((arg) => (arg === "" || /\s/.test(arg) ? `"${arg}"` : arg)).join(" ");
}

/** What a load sends: undefined when the line is blank. */
export function sdCppArgsField(text: string | null | undefined): string[] | undefined {
  const args = splitSdCppArgs(text ?? "");
  return args.length > 0 ? args : undefined;
}

export function readSdCppArgs(): Record<string, string> {
  try {
    const value = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    if (!value || typeof value !== "object" || Array.isArray(value)) return {};
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(value)) if (typeof v === "string" && v.trim()) out[k] = v;
    return out;
  } catch {
    return {};
  }
}

export function withSdCppArgs(
  all: Record<string, string>,
  modelKey: string,
  text: string,
): Record<string, string> {
  if (!modelKey) return all;
  const next = { ...all };
  if (text.trim()) next[modelKey] = text;
  else delete next[modelKey];
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // storage may be blocked
  }
  return next;
}

/** The text a model's field shows: what this browser saved for it, else what its loaded server runs with. */
export function sdCppArgsShown(
  all: Record<string, string>,
  modelKey: string,
  loadedArgs: readonly string[] | null | undefined,
): string {
  if (!modelKey) return "";
  return modelKey in all ? all[modelKey] : joinSdCppArgs(loadedArgs);
}
