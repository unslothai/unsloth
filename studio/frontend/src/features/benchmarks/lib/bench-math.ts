// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Presets, prompts and the numbers behind the chart. Kept free of React and of `@/`
// imports so node --test can load it directly.

export interface VariantLoad {
  speculative_type?: string | null;
  spec_draft_n_max?: number | null;
  cache_type_kv?: string | null;
  max_seq_length?: number;
  n_parallel?: number | null;
  spec_draft_cache_type?: string | null;
  gpu_memory_mode?: "auto" | "manual";
  gpu_layers?: number;
  n_cpu_moe?: number;
  // biome-ignore lint/style/useNamingConvention: API schema
  llama_extra_args?: string[] | null;
}

/** What the offload sweep scales its rows by: the model's block and MoE layer counts. */
export interface ModelShape {
  layers: number | null;
  moeLayers: number | null;
}

export interface Variant {
  label: string;
  load: VariantLoad;
}

export type SweepKind =
  | "spec"
  | "draft"
  | "ngram"
  | "dspark"
  | "kv"
  | "context"
  | "parallel"
  | "offload"
  | "tune";
export const SWEEP_KINDS: SweepKind[] = [
  "spec",
  "draft",
  "ngram",
  "dspark",
  "kv",
  "context",
  "parallel",
  "offload",
];

/** Named as Run Settings names the setting each one varies. */
export const SWEEP_TITLE: Record<SweepKind, string> = {
  spec: "Speculative Decoding",
  draft: "MTP Draft Tokens",
  ngram: "Ngram Tuning",
  dspark: "DSpark Tuning",
  kv: "KV Cache Dtype",
  context: "Context",
  parallel: "Parallel Slots",
  offload: "RAM Offload",
  tune: "Auto-tune",
};

export const SWEEP_BLURB: Record<SweepKind, string> = {
  spec: "Every speculation mode, from off to MTP + ngram. Modes this model can't run are skipped with the reason.",
  draft:
    "Speculation off against MTP at 1 to 8 draft tokens. Finds the depth where drafting stops paying.",
  ngram:
    "Ngram alone, MTP alone and both together, across the ngram key length and discard floor.",
  dspark:
    "Speculation off against the DSpark drafter at 1 to 8 draft tokens, plus its draft cache at q8_0 and q4_0. Needs a model that ships one.",
  kv: "f16, q8_0 and q4_0 KV cache. Smaller caches fit more context but can cost speed.",
  context:
    "The same short prompt at growing context windows, with load time for each. It measures what reserving the KV cache costs, not decoding with that much context filled.",
  parallel:
    "1, 2 and 4 decode slots, each row running as many requests at once as it has slots: total throughput across all streams, plus each stream's own speed.",
  offload:
    "For MoE models bigger than VRAM: the automatic fit, then expert layers moved to RAM from all of them down to none. Every row runs at 8K context. Dense models get GPU layer steps instead.",
  tune: "Off, MTP at 1 to 4 draft tokens, ngram, and MTP + ngram. Picks the fastest and hands it to chat.",
};

/** Fixed colour slot per speculative family: colour follows the mode, never its rank. */
export const FAMILIES = [
  "mtp",
  "mtp+ngram",
  "ngram",
  "auto",
  "dspark",
  "dflash",
  "other",
  "off",
] as const;
export type Family = (typeof FAMILIES)[number];

export const FAMILY_LABEL: Record<Family, string> = {
  mtp: "MTP",
  "mtp+ngram": "MTP + ngram",
  ngram: "Ngram",
  auto: "Auto",
  dspark: "DSpark",
  dflash: "DFlash",
  other: "Other",
  off: "Speculation off",
};

export function familyOf(load: VariantLoad): Family {
  if (load.speculative_type === undefined) return "other";
  const raw = String(load.speculative_type ?? "auto")
    .toLowerCase()
    .trim();
  if (raw === "off" || raw === "none" || raw === "disabled") return "off";
  if (raw === "mtp+ngram" || raw === "ngram+mtp") return "mtp+ngram";
  if (raw === "mtp" || raw === "draft-mtp") return "mtp";
  if (raw === "ngram" || raw === "ngram-mod" || raw === "ngram-simple")
    return "ngram";
  if (raw === "auto" || raw === "default" || raw === "") return "auto";
  if (raw === "dspark" || raw === "draft-dspark") return "dspark";
  if (raw === "dflash" || raw === "draft-dflash") return "dflash";
  return "other";
}

/** Every spelling of a speculative mode folded to one, so requested and served compare. */
export function canonicalSpec(raw: string | null | undefined): string {
  const s = String(raw ?? "")
    .toLowerCase()
    .trim();
  if (!s || s === "default") return "auto";
  if (s === "none" || s === "disable" || s === "disabled") return "off";
  // Before the list below: EAGLE-3 can run ahead of ngram-mod too.
  if (s.includes("eagle3")) return "eagle3";
  if (s.includes(",")) {
    const mtp = s.includes("mtp");
    const ngram = s.includes("ngram");
    if (mtp && ngram) return "mtp+ngram";
    if (mtp) return "mtp";
    // A spilled DFlash load runs behind ngram-mod, and still counts as DFlash.
    if (s.includes("dspark")) return "dspark";
    if (s.includes("dflash")) return "dflash";
    if (ngram) return "ngram";
  }
  if (s === "draft-mtp") return "mtp";
  if (s === "ngram-mod") return "ngram";
  if (s === "draft-dspark") return "dspark";
  if (s === "draft-dflash") return "dflash";
  return s;
}

// llama.cpp's ngram-mod drafter as two one-variable sweeps, so a winning rung names its knob:
// the floor sweep holds the key at stock 24, the key sweep holds the floor at 8.
export const NGRAM_N_MAX = 64;
export interface NgramStep {
  match: number;
  min: number;
}
export const NGRAM_STOCK: NgramStep = { match: 24, min: 48 };
const FLOOR_SWEEP: NgramStep[] = [2, 8, 16, 32, 48].map((min) => ({
  match: 24,
  min,
}));
const KEY_SWEEP: NgramStep[] = [4, 8, 12, 16, 24].map((match) => ({
  match,
  min: 8,
}));
export const NGRAM_STEPS: NgramStep[] = [...FLOOR_SWEEP, ...KEY_SWEEP].filter(
  (s, i, all) =>
    all.findIndex((o) => o.match === s.match && o.min === s.min) === i,
);

export function ngramArgs(step: NgramStep): string[] {
  return [
    "--spec-ngram-mod-n-match",
    String(step.match),
    "--spec-ngram-mod-n-min",
    String(step.min),
    "--spec-ngram-mod-n-max",
    String(NGRAM_N_MAX),
  ];
}

function ngramTag(s: NgramStep): string {
  const stock = s.match === NGRAM_STOCK.match && s.min === NGRAM_STOCK.min;
  return `match ${s.match}, min ${s.min}${stock ? " (stock)" : ""}`;
}

const OFF: Variant = {
  label: "Speculation off",
  load: { speculative_type: "off", spec_draft_n_max: null },
};

export function sweepVariants(
  kind: SweepKind,
  maxContext?: number | null,
  shape?: ModelShape | null,
): Variant[] {
  switch (kind) {
    case "offload":
      return offloadVariants(shape);
    case "spec":
      return [
        OFF,
        {
          label: "Auto (default)",
          load: { speculative_type: "auto", spec_draft_n_max: null },
        },
        {
          label: "Ngram",
          load: { speculative_type: "ngram", spec_draft_n_max: null },
        },
        ...[2, 3, 4].map((n) => ({
          label: `MTP · ${n} draft tokens`,
          load: { speculative_type: "mtp", spec_draft_n_max: n },
        })),
        ...[2, 3, 4].map((n) => ({
          label: `MTP + ngram · ${n} draft tokens`,
          load: { speculative_type: "mtp+ngram", spec_draft_n_max: n },
        })),
        {
          label: "DSpark · 3 draft tokens",
          load: { speculative_type: "dspark", spec_draft_n_max: 3 },
        },
        {
          label: "DFlash · 3 draft tokens",
          load: { speculative_type: "dflash", spec_draft_n_max: 3 },
        },
      ];
    case "draft":
      return [
        OFF,
        ...[1, 2, 3, 4, 6, 8].map((n) => ({
          label: `MTP · ${n} draft token${n === 1 ? "" : "s"}`,
          load: { speculative_type: "mtp", spec_draft_n_max: n },
        })),
      ];
    case "ngram":
      return [
        OFF,
        ...[2, 3, 4].map((n) => ({
          label: `MTP · ${n} draft tokens`,
          load: { speculative_type: "mtp", spec_draft_n_max: n },
        })),
        ...NGRAM_STEPS.flatMap((s) => [
          {
            label: `Ngram · ${ngramTag(s)}`,
            load: {
              speculative_type: "ngram",
              spec_draft_n_max: null,
              llama_extra_args: ngramArgs(s),
            },
          },
          {
            label: `MTP + ngram · ${ngramTag(s)}`,
            load: {
              speculative_type: "mtp+ngram",
              spec_draft_n_max: 3,
              llama_extra_args: ngramArgs(s),
            },
          },
        ]),
      ];
    case "dspark":
      return [
        OFF,
        ...[1, 2, 3, 4, 6, 8].map((n) => ({
          label: `DSpark · ${n} draft token${n === 1 ? "" : "s"}`,
          load: { speculative_type: "dspark", spec_draft_n_max: n },
        })),
        ...["q8_0", "q4_0"].map((t) => ({
          label: `DSpark · 3 draft tokens · draft KV ${t}`,
          load: {
            speculative_type: "dspark",
            spec_draft_n_max: 3,
            spec_draft_cache_type: t,
          },
        })),
        {
          label: "MTP · 3 draft tokens",
          load: { speculative_type: "mtp", spec_draft_n_max: 3 },
        },
      ];
    case "kv":
      return ["f16", "q8_0", "q4_0"].map((t) => ({
        label: `KV cache ${t}`,
        load: { cache_type_kv: t },
      }));
    case "context":
      return contextSteps(maxContext).map((n) => ({
        label: `Context ${fmtTokens(n)}`,
        load: { max_seq_length: n },
      }));
    case "parallel":
      return [1, 2, 4].map((n) => ({
        label: `${n} parallel slot${n === 1 ? "" : "s"}`,
        load: { n_parallel: n },
      }));
    case "tune":
      return [
        OFF,
        ...[1, 2, 3, 4].map((n) => ({
          label: `MTP · ${n} draft token${n === 1 ? "" : "s"}`,
          load: { speculative_type: "mtp", spec_draft_n_max: n },
        })),
        {
          label: `Ngram · ${ngramTag(NGRAM_STOCK)}`,
          load: {
            speculative_type: "ngram",
            spec_draft_n_max: null,
            llama_extra_args: ngramArgs(NGRAM_STOCK),
          },
        },
        ...[2, 3].map((n) => ({
          label: `MTP + ngram · ${n} draft tokens`,
          load: {
            speculative_type: "mtp+ngram",
            spec_draft_n_max: n,
            llama_extra_args: ngramArgs(NGRAM_STOCK),
          },
        })),
      ];
  }
}

const ALL_EXPERTS_LABEL = "Experts on CPU · all";

/** Context every offload row loads at: the backend's own offload cap, so the Auto row compares. */
export const OFFLOAD_CONTEXT = 8192;

/** Least VRAM first, so the first out of memory row lets the runner skip the rest. The backend clamps n_cpu_moe. */
export function offloadVariants(shape?: ModelShape | null): Variant[] {
  const ctx = OFFLOAD_CONTEXT;
  const auto: Variant = {
    label: "Auto fit",
    load: { gpu_memory_mode: "auto", gpu_layers: -1, n_cpu_moe: 0, max_seq_length: ctx },
  };
  const manual = (gpu_layers: number, n_cpu_moe: number) => ({
    gpu_memory_mode: "manual" as const,
    gpu_layers,
    n_cpu_moe,
    max_seq_length: ctx,
  });
  const moe = shape?.moeLayers ?? null;
  const layers = shape?.layers ?? null;
  if (moe === 0 && layers) {
    const steps = [...new Set([0.25, 0.5, 0.75].map((f) => Math.max(1, Math.round(layers * f))))];
    return [
      auto,
      ...steps.map((k) => ({
        label: `GPU layers · ${k} of ${layers}`,
        load: manual(k, 0),
      })),
      { label: "All on GPU", load: manual(999, 0) },
    ];
  }
  // Unknown shape: the backend clamps, so fixed counts still read sensibly.
  const counts = moe
    ? [...new Set([0.75, 0.5, 0.25].map((f) => Math.round(moe * f)))].filter(
        (n) => n > 0 && n < moe,
      )
    : [32, 24, 16, 8];
  return [
    auto,
    {
      label: moe ? `${ALL_EXPERTS_LABEL} ${moe} layers` : ALL_EXPERTS_LABEL,
      load: manual(999, moe ?? 999),
    },
    ...counts.map((n) => ({
      label: moe ? `Experts on CPU · ${n} of ${moe} layers` : `Experts on CPU · ${n} layers`,
      load: manual(999, n),
    })),
    { label: "All on GPU", load: manual(999, 0) },
  ];
}

/** How much VRAM a manual row asks for, higher is more: the runner's skip-after-OOM order. */
export function offloadDemand(load: VariantLoad): number | null {
  if (load.gpu_memory_mode !== "manual") return null;
  return (load.gpu_layers ?? 999) * 1000 - (load.n_cpu_moe ?? 0);
}

/** How much a setting asks of the machine: the tie-break when two rows run alike. */
function complexity(v: Variant | undefined): number {
  if (!v) return 99;
  const family = familyOf(v.load);
  const rank: Record<Family, number> = {
    off: 0,
    ngram: 1,
    mtp: 2,
    "mtp+ngram": 3,
    auto: 4,
    dspark: 5,
    dflash: 5,
    other: 6,
  };
  return (
    rank[family] * 10 +
    (v.load.spec_draft_n_max ?? 0) +
    (v.load.llama_extra_args?.length ? 1 : 0)
  );
}

/** Within 3% of the fastest, the simpler setting wins: the difference is noise, the extra work is not. */
export const TUNE_MARGIN = 0.03;

/** A row's mean and the range of its measured reps. */
export interface Spread {
  mean: number;
  min: number;
  max: number;
}

/** Two rows are a tie when their per-rep ranges overlap or their means sit within TUNE_MARGIN. */
export function tied(a: Spread, b: Spread): boolean {
  const top = Math.max(a.mean, b.mean);
  if (top <= 0 || Math.abs(a.mean - b.mean) <= top * TUNE_MARGIN) return true;
  return a.min <= b.max && b.min <= a.max;
}

/** The fastest row, or the simplest one tied with it (fewer drafters, then lower depth): Auto-tune's pick.
 *  `fastest` is set when the pick gave it up for a simpler setting. */
export function simplestTied<T extends Spread & { label: string }>(
  rows: T[],
  variants: Variant[],
): { pick: T; fastest: T | null } | null {
  if (rows.length === 0) return null;
  const fastest = rows.reduce((a, b) => (b.mean > a.mean ? b : a));
  const byLabel = new Map(variants.map((v) => [v.label, v]));
  const pick = rows
    .filter((r) => r === fastest || tied(r, fastest))
    .reduce((a, b) => {
      const ca = complexity(byLabel.get(a.label));
      const cb = complexity(byLabel.get(b.label));
      return cb < ca || (cb === ca && b.mean > a.mean) ? b : a;
    });
  return { pick, fastest: pick === fastest ? null : fastest };
}

/** The row that sums a run up: Auto-tune's pick, else the fastest. `tiedWith` is the other one of the two. */
export function bestOf<T extends Spread & { label: string }>(
  rows: T[],
  config: { sweep: SweepKind; variants: Variant[] },
): { best: T; tiedWith: T | null } | null {
  const chosen = simplestTied(rows, config.variants);
  if (!chosen) return null;
  const { pick, fastest } = chosen;
  return config.sweep === "tune" || !fastest
    ? { best: pick, tiedWith: fastest }
    : { best: fastest, tiedWith: pick };
}

/** Over the baseline, for the pick when it beats it, else the fastest challenger (below 1 when nothing did). */
export function speedupOver(
  pick: Spread | null,
  challenger: Spread | null,
  base: Spread | null,
): number | null {
  if (!challenger || !base || base.mean <= 0) return null;
  const row = pick && pick.mean > base.mean ? pick : challenger;
  return row.mean / base.mean;
}

/** Never below what the server runs: after a small explicit load, max_context_length reports that load's window. */
export function residentContextTop(
  status:
    | {
        max_context_length?: number | null;
        context_length?: number | null;
        native_context_length?: number | null;
      }
    | null
    | undefined,
): number | null {
  return (
    Math.max(status?.max_context_length ?? 0, status?.context_length ?? 0) ||
    status?.native_context_length ||
    null
  );
}

export function contextSteps(maxContext?: number | null): number[] {
  const top = maxContext && maxContext > 0 ? maxContext : 32768;
  const out: number[] = [];
  for (let n = 4096; n <= top; n *= 2) out.push(n);
  if (out.length === 0) out.push(top);
  else if (out[out.length - 1] !== top && top > out[out.length - 1])
    out.push(top);
  return out.slice(-5);
}

export function fmtTokens(n: number): string {
  if (n >= 1024 && n % 1024 === 0) return `${n / 1024}K`;
  return n.toLocaleString("en-US");
}

export function defaultBaseline(variants: Variant[]): string | null {
  const auto = variants.find((v) => v.load.gpu_memory_mode === "auto");
  if (auto) return auto.label;
  const off = variants.find((v) => familyOf(v.load) === "off");
  return off?.label ?? variants[0]?.label ?? null;
}


export interface LoadPayload extends VariantLoad {
  model_path: string;
  force_reload?: boolean;
}

export interface ServedStatus {
  speculative_type?: string | null;
  /** What llama-server was started with; speculative_type is what the load asked for. */
  speculative_type_served?: string | null;
  spec_fallback_reason?: string | null;
  cache_type_kv?: string | null;
  /** The KV dtype llama-server runs, env and extras included; set even when Studio passed no flag. */
  cache_type_kv_served?: string | null;
  /** Draft depth and draft KV dtype llama-server runs; a start-up retry can change the dtype. */
  spec_draft_n_max_served?: number | null;
  spec_draft_cache_type_served?: string | null;
  parallel_slots?: number | null;
  /** A virtualised Mac GPU: every load is rewritten to run on the CPU. */
  gpu_placement_paravirtual?: boolean | null;
  context_length?: number | null;
  offloaded_layers?: number | null;
  /** A GPU was detected but llama.cpp's GPU backend did not start. */
  gpu_backend_unavailable?: boolean | null;
  n_cpu_moe?: number | null;
  /** The loaded model's MoE layer count, the ceiling llama.cpp clamps n_cpu_moe to. */
  n_moe_layers?: number | null;
  /** Whether llama-server takes a draft KV dtype; without the flags the backend drops it. */
  draft_cache_type?: boolean | null;
}

const NGRAM_FLAGS = [
  "--spec-ngram-mod-n-match",
  "--spec-ngram-mod-n-min",
  "--spec-ngram-mod-n-max",
];

// The backend's fallback codes, in words a user can act on.
const FALLBACK_REASON: Record<string, string> = {
  binary_no_mtp: "this llama.cpp build has no MTP support",
  binary_outdated: "the installed llama.cpp is too old for this mode",
  drafter_not_found: "this model ships no drafter for this mode",
  runtime_error: "llama-server refused the drafter at start-up",
  mtp_partial_offload: "MTP needs the whole model on the GPU",
  drafter_no_vram: "no VRAM left for the drafter",
  mla_mtp_disabled: "MTP is disabled for this attention type",
};

export function describeFallback(code: string): string {
  return FALLBACK_REASON[code] ?? code.replace(/_/g, " ");
}


// Extras go after the backend's managed flags and win, so chat's copies are dropped when the row
// sets that field. Arity matches llama_server_args.
const OFFLOAD_VALUE_FLAGS = ["-ngl", "--gpu-layers", "--n-gpu-layers", "-ncmoe", "--n-cpu-moe", "-fit", "--fit"];
const OFFLOAD_BOOL_FLAGS = ["-cmoe", "--cpu-moe"];
const SPEC_DEPTH_FLAGS = ["--draft-max", "--spec-draft-n-max"];
const SPEC_MIN_DEPTH_FLAGS = ["--draft-min", "--spec-draft-n-min"];
// The loader treats --spec-type / --spec-default as owning the mode and skips the row's own.
const SPEC_MODE_VALUE_FLAGS = ["--spec-type"];
const SPEC_MODE_BOOL_FLAGS = ["--spec-default"];
// A draft model left in place makes llama.cpp infer a spec type from its GGUF when none is sent.
const DRAFT_SOURCE_FLAGS = ["--spec-draft-model", "-md", "--model-draft", "--spec-draft-hf", "-hfd", "-hfrd", "--hf-repo-draft"];
const NO_MODEL_DRAFTER: ReadonlySet<Family> = new Set(["off", "ngram"]);
const CONTEXT_FLAGS = ["-c", "--ctx-size"];
const KV_CACHE_FLAGS = ["-ctk", "--cache-type-k", "-ctv", "--cache-type-v"];
const DRAFT_CACHE_FLAGS = [
  "-ctkd",
  "--cache-type-k-draft",
  "--spec-draft-type-k",
  "-ctvd",
  "--cache-type-v-draft",
  "--spec-draft-type-v",
];

/** The flag as the loader reads it: underscores fold to hyphens in long flags. */
function flagName(arg: string): string {
  const name = arg.trim().split("=", 1)[0];
  return name.startsWith("--") ? name.replace(/_/g, "-") : name;
}

function stripFlags(
  args: readonly string[],
  valueFlags: readonly string[],
  boolFlags: readonly string[] = [],
): string[] {
  const out: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const name = flagName(args[i]);
    if (valueFlags.includes(name)) {
      if (!args[i].includes("=")) i++;
      continue;
    }
    if (boolFlags.includes(name)) continue;
    out.push(args[i]);
  }
  return out;
}

/** `specHeld`: the speculative mode is one the sweep holds, so chat's own draft minimum stays. */
export function variantLoad<T extends LoadPayload>(
  base: T,
  variant: Variant,
  specHeld = false,
): T {
  const { llama_extra_args: extra, ...rest } = variant.load;
  const load = variant.load;
  let baseArgs = base.llama_extra_args ?? [];
  if (load.gpu_memory_mode !== undefined)
    baseArgs = stripFlags(baseArgs, OFFLOAD_VALUE_FLAGS, OFFLOAD_BOOL_FLAGS);
  if (load.speculative_type !== undefined)
    baseArgs = stripFlags(
      baseArgs,
      [
        ...SPEC_MODE_VALUE_FLAGS,
        ...SPEC_DEPTH_FLAGS,
        ...(specHeld ? [] : SPEC_MIN_DEPTH_FLAGS),
        ...(NO_MODEL_DRAFTER.has(familyOf(load)) ? DRAFT_SOURCE_FLAGS : []),
      ],
      SPEC_MODE_BOOL_FLAGS,
    );
  if (extra?.some((a) => NGRAM_FLAGS.includes(a))) baseArgs = stripFlags(baseArgs, NGRAM_FLAGS);
  if (load.max_seq_length !== undefined) baseArgs = stripFlags(baseArgs, CONTEXT_FLAGS);
  if (load.cache_type_kv !== undefined) baseArgs = stripFlags(baseArgs, KV_CACHE_FLAGS);
  if (load.spec_draft_cache_type !== undefined) baseArgs = stripFlags(baseArgs, DRAFT_CACHE_FLAGS);
  return {
    ...base,
    ...rest,
    // Explicit: omitted, the backend re-applies the last row's stored args.
    llama_extra_args: [...baseArgs, ...(extra ?? [])],
    // A fresh server per row: timings include the load, and no drafter cache carries over.
    force_reload: true,
  };
}

/** Why a load did not give this row what it asked for, or null when it did. */
export function servedMismatch(
  variant: Variant,
  st: ServedStatus,
): string | null {
  // Every manual placement becomes gpu_layers=0 there.
  if (variant.load.gpu_memory_mode === "manual" && st.gpu_placement_paravirtual)
    return "this Mac's GPU is virtualised, so every load runs on the CPU";
  // A CPU-only build still loads a manual placement, so rows like "All on GPU" would chart CPU decoding.
  const wantGpu = variant.load.gpu_memory_mode === "manual" && (variant.load.gpu_layers ?? 0) > 0;
  if (wantGpu && st.gpu_backend_unavailable)
    return "llama.cpp's GPU backend did not start, so this load ran on the CPU";
  if (wantGpu && st.offloaded_layers === 0)
    return "The server placed no layers on the GPU";
  // Unknown-shape rows use fixed expert counts; past the model's MoE count they repeat a row already run.
  const wantMoe = variant.load.gpu_memory_mode === "manual" ? (variant.load.n_cpu_moe ?? 0) : 0;
  if (wantMoe > 0 && st.n_cpu_moe === 0)
    return "This model has no expert layers to keep on the CPU";
  const moe = st.n_moe_layers ?? 0;
  if (wantMoe > 0 && moe > 0 && wantMoe >= moe && !variant.label.startsWith(ALL_EXPERTS_LABEL))
    return `This model has ${moe} expert layers, so this row repeats ${ALL_EXPERTS_LABEL}`;
  const want = variant.load.speculative_type;
  // A fallback only fails a forced mode; Auto's fallback is the default config we mean to measure.
  if (
    want !== undefined &&
    want !== null &&
    canonicalSpec(want) !== "auto" &&
    st.spec_fallback_reason
  )
    return describeFallback(st.spec_fallback_reason);
  if (want !== undefined && want !== null && canonicalSpec(want) !== "auto") {
    // The requested mode stays in speculative_type when a build without ngram flags runs MTP alone.
    const got = canonicalSpec(st.speculative_type_served ?? st.speculative_type);
    if (got !== canonicalSpec(want))
      return `The server ran ${got} instead of ${canonicalSpec(want)}`;
    const depth = variant.load.spec_draft_n_max;
    const ranDepth = st.spec_draft_n_max_served;
    if (depth && typeof ranDepth === "number" && ranDepth !== depth)
      return `The server drafted ${ranDepth} tokens instead of ${depth}`;
  }
  const ranKv = servedKv(st as Record<string, unknown>);
  if (variant.load.cache_type_kv && ranKv && ranKv !== variant.load.cache_type_kv) {
    return `The server ran KV ${ranKv} instead of ${variant.load.cache_type_kv}`;
  }
  if (variant.load.spec_draft_cache_type && st.draft_cache_type === false)
    return "this llama.cpp build has no draft KV cache flags, so the drafter kept its default cache";
  const wantDraftKv = variant.load.spec_draft_cache_type;
  const ranDraftKv = st.spec_draft_cache_type_served;
  if (wantDraftKv && ranDraftKv && ranDraftKv !== wantDraftKv)
    return `The server ran draft KV ${ranDraftKv} instead of ${wantDraftKv}`;
  // A build without --kv-unified clamps multi-slot loads back to one.
  const wantSlots = variant.load.n_parallel;
  if (
    wantSlots != null &&
    wantSlots > 1 &&
    typeof st.parallel_slots === "number" &&
    st.parallel_slots < wantSlots
  ) {
    return `The server ran ${st.parallel_slots} parallel slot${st.parallel_slots === 1 ? "" : "s"} instead of ${wantSlots}`;
  }
  // A load can clamp the context to what fits, so a row would chart a smaller window under its label.
  const wantCtx = variant.load.max_seq_length;
  if (
    wantCtx != null &&
    wantCtx > 0 &&
    typeof st.context_length === "number" &&
    st.context_length < wantCtx
  ) {
    return `The server ran a ${st.context_length}-token context instead of ${wantCtx}`;
  }
  return null;
}

/** Why a row can't be compared with the first measured one: it lost a setting the sweep holds, chosen by
 *  Auto, in chat's sheet or in its extra flags alike. Settings the row itself varies are its own. */
export function heldMismatch(
  sweep: SweepKind,
  base: VariantLoad,
  variant: Variant,
  first: ServedStatus,
  st: ServedStatus,
): string | null {
  const own = variant.load;
  const differs = (what: string, ran: unknown, held: unknown) =>
    ran != null && held != null && ran !== held
      ? `The server ran ${what} ${ran} instead of the ${held} the other rows ran`
      : null;
  const spec = (s: ServedStatus) => {
    const mode = canonicalSpec(s.speculative_type_served ?? s.speculative_type);
    return RAN_LABEL[mode] ?? mode;
  };
  const kv = (s: ServedStatus) => servedKv(s as Record<string, unknown>);
  const varies = {
    spec: own.speculative_type !== undefined,
    // Auto-tune compares whole setups, so what Auto picks for slots and KV is part of each row.
    kv: own.cache_type_kv !== undefined || (sweep === "tune" && !base.cache_type_kv),
    // The drafter's cache follows the mode, and on some backends the main cache.
    draftKv: own.spec_draft_cache_type !== undefined,
    slots: own.n_parallel !== undefined || sweep === "tune",
    context: own.max_seq_length !== undefined,
  };
  return (
    (varies.spec
      ? null
      : (differs("speculation", spec(st), spec(first)) ??
        differs("draft depth", st.spec_draft_n_max_served, first.spec_draft_n_max_served))) ??
    (varies.kv ? null : differs("KV", kv(st), kv(first))) ??
    (varies.spec || varies.kv || varies.draftKv
      ? null
      : differs("draft KV", st.spec_draft_cache_type_served, first.spec_draft_cache_type_served)) ??
    (varies.slots ? null : differs("parallel slots", st.parallel_slots, first.parallel_slots)) ??
    (varies.context ? null : differs("context", st.context_length, first.context_length))
  );
}

/** The KV dtype a load ran: the served pair when the backend reports it, else what Studio passed. */
function servedKv(st: Record<string, unknown>): string | null {
  const ran = st.cache_type_kv_served ?? st.cache_type_kv;
  return typeof ran === "string" && ran ? ran : null;
}

const DRAFTED: ReadonlySet<string> = new Set(["mtp", "mtp+ngram", "dspark", "dflash"]);

// Sweeps whose rows set speculation themselves; the others hold it where the first row ran.
const SPEC_SWEEPS: ReadonlySet<SweepKind> = new Set(["spec", "draft", "ngram", "dspark", "tune"]);

/** Later rows inherit from the first loaded one: Auto refitted per row moves expert spill and MTP too. */
export function pinFromServed(
  sweep: SweepKind,
  base: VariantLoad,
  served: Record<string, unknown>,
): VariantLoad {
  const pin: VariantLoad = {};
  const ctx = served.context_length;
  const ownContext = sweep === "context" || sweep === "offload";
  // An explicit context the server clamped is held where it landed, or a lighter row would get more.
  const asked = base.max_seq_length ?? 0;
  if (!ownContext && typeof ctx === "number" && ctx > 0 && (asked <= 0 || ctx < asked))
    pin.max_seq_length = ctx;
  // Auto picks slots and KV per load (fewer slots for f16, q8_0 when slots × context won't fit).
  const slots = served.parallel_slots;
  if (sweep !== "parallel" && sweep !== "tune" && base.n_parallel == null && typeof slots === "number" && slots > 0)
    pin.n_parallel = slots;
  // What llama-server ran, env and extras included; Studio's own field is null when it passed no flag,
  // and Auto can then move a hungrier row to q8_0. Asymmetric K/V has no single dtype to hold.
  const kv = servedKv(served);
  const extrasSetKv = stripFlags(base.llama_extra_args ?? [], KV_CACHE_FLAGS).length !== (base.llama_extra_args ?? []).length;
  if (sweep !== "kv" && sweep !== "tune" && !base.cache_type_kv && !extrasSetKv && kv && !kv.includes("/"))
    pin.cache_type_kv = kv;
  // Auto resolves per load, and a forced mode can fall back on one; pin what ran. "default" (--spec-default) has no row to name it.
  // Auto's fallbacks on a build without ngram-mod emit no --spec-type, so nothing is served: off.
  const ran =
    served.speculative_type_served == null && typeof served.spec_fallback_reason === "string" && served.spec_fallback_reason
      ? "none"
      : served.speculative_type_served;
  // Chat's own --spec-type stays on every row, so there is nothing for Auto to change.
  const extras = base.llama_extra_args ?? [];
  const extrasSetSpec = stripFlags(extras, SPEC_MODE_VALUE_FLAGS, SPEC_MODE_BOOL_FLAGS).length !== extras.length;
  if (
    !SPEC_SWEEPS.has(sweep) &&
    !extrasSetSpec &&
    typeof ran === "string" &&
    ran !== "default"
  ) {
    const mode = canonicalSpec(ran);
    const depth = served.spec_draft_n_max_served;
    if (mode === "off" || mode === "ngram") {
      pin.speculative_type = mode;
      pin.spec_draft_n_max = null;
    } else if (DRAFTED.has(mode) && typeof depth === "number" && depth > 0) {
      pin.speculative_type = mode;
      pin.spec_draft_n_max = depth;
    }
  }
  return pin;
}

/** Held from the first row on: what chat runs and the restore returns to, not what Auto picks for row 1. */
export function heldFromChat(
  sweep: SweepKind,
  base: VariantLoad,
  chatServed: Record<string, unknown>,
): VariantLoad {
  const p = pinFromServed(sweep, base, chatServed);
  // A mode forced in chat holds from row 1, unless the sheet was changed since that load.
  const forced = canonicalSpec(base.speculative_type);
  const holdsSpec =
    forced !== "auto" &&
    forced === canonicalSpec(chatServed.speculative_type as string | null) &&
    (base.spec_draft_n_max == null || base.spec_draft_n_max === p.spec_draft_n_max);
  return {
    // With context and slots fixed, Auto can't refit row 1 bigger and squeeze the drafter out.
    ...(p.max_seq_length !== undefined ? { max_seq_length: p.max_seq_length } : {}),
    ...(p.n_parallel !== undefined ? { n_parallel: p.n_parallel } : {}),
    ...(p.cache_type_kv !== undefined ? { cache_type_kv: p.cache_type_kv } : {}),
    ...(holdsSpec && p.speculative_type !== undefined
      ? { speculative_type: p.speculative_type, spec_draft_n_max: p.spec_draft_n_max }
      : {}),
  };
}

/** What a picked model is first loaded with. Chat's placement was set for chat's own model, so an offload
 *  sweep switches on Auto fit and the others on their first row, not on settings no row would run. */
export function switchVariant(sweep: SweepKind, variants: readonly Variant[]): Variant {
  return sweep === "offload" ? offloadVariants()[0] : variants[0];
}

/** A load or generation that failed for memory, so the runner can skip the hungrier rows after it. */
export function looksOutOfMemory(message: string): boolean {
  // The last two are Studio's own refusals before llama-server starts (GpuMemoryShortError).
  return /out of memory|OOM|failed to allocate|couldn't allocate memory|cudaMalloc|hipMalloc|ErrorOutOfDeviceMemory|not enough (video )?memory|needs? about [\d.]+ Gi?B|only [\d.]+ Gi?B (is free|remains)/i.test(
    message,
  );
}

/** Out of memory on the GPU. When system RAM ran out instead, a GPU-heavier row needs less of it. */
export function looksOutOfVram(message: string): boolean {
  return (
    looksOutOfMemory(message) &&
    !/outside the GPU|ggml_backend_cpu_buffer|allocate CPU/i.test(message)
  );
}

/** Over its time limit a generation ran slow, which must not skip the GPU-heavier rows; a memory error does. */
export function generationStop(
  timedOut: boolean,
  message: string,
): { limited: boolean; slow: boolean } {
  const oom = looksOutOfMemory(message);
  return { limited: timedOut || oom, slow: timedOut && !oom };
}

/** The prompt a lane runs: lanes spread over the set only when prompts rotate. */
export function lanePromptIndex(rotate: boolean, rep: number, lane: number, count: number): number {
  return rotate ? (rep + lane) % count : 0;
}

/** The row with the pin underneath: a field the row sets itself always wins. */
export function withPin(variant: Variant, pin: VariantLoad | null): Variant {
  return pin ? { ...variant, load: { ...pin, ...variant.load } } : variant;
}

const RAN_LABEL: Record<string, string> = {
  mtp: "MTP",
  "mtp+ngram": "MTP + ngram",
  dspark: "DSpark",
  dflash: "DFlash",
  eagle3: "EAGLE-3",
  ngram: "ngram",
  off: "no drafting",
  auto: "llama.cpp default",
};

/** What a row actually ran, e.g. "149K ctx · MTP ×1", so Auto's own choices are visible. */
export function servedNote(served: Record<string, unknown> | undefined): string {
  if (!served) return "";
  const parts: string[] = [];
  const ctx = served.context_length;
  if (typeof ctx === "number" && ctx > 0) parts.push(`${fmtTokens(ctx)} ctx`);
  const ran = served.speculative_type_served;
  if (typeof ran === "string") {
    const mode = canonicalSpec(ran);
    const depth = served.spec_draft_n_max_served;
    const label = RAN_LABEL[mode] ?? ran;
    parts.push(typeof depth === "number" && depth > 0 ? `${label} ×${depth}` : label);
  } else if (canonicalSpec(served.speculative_type as string | null) === "off") {
    // Off emits no --spec-type at all, so there is nothing launched to report.
    parts.push(RAN_LABEL.off);
  }
  return parts.join(" · ");
}


/** Splits a context every row was served with out of their notes, so a table can say it once. */
export function sharedContext(notes: Record<string, string>): {
  context: string | null;
  notes: Record<string, string>;
} {
  const said = Object.entries(notes).filter(([, note]) => note);
  const first = said[0]?.[1].split(" · ")[0] ?? "";
  if (
    said.length < 2 ||
    !first.endsWith(" ctx") ||
    !said.every(([, note]) => note.startsWith(`${first} · `))
  )
    return { context: null, notes };
  return {
    context: first,
    notes: Object.fromEntries(
      said.map(([label, note]) => [label, note.slice(first.length + 3)]),
    ),
  };
}

export interface PromptSet {
  id: string;
  name: string;
  hint: string;
  prompts: string[];
}

// Several per set: ngram's cache learns a repeated answer, so one prompt would measure copying.
// Each turn replays the whole history the way chat does. See api/chat-session.ts.

type SessionPolicy = { permissionMode: string; sandboxLevel: string };

/** A synthetic conversation has no Full access grant. A change can tighten the snapshot, never widen it. */
export function withSessionPermissions(
  fields: Record<string, unknown>,
  live: SessionPolicy,
): Record<string, unknown> {
  const { confirm_tool_calls: _confirm, ...rest } = fields;
  const mode = live.permissionMode;
  const keepMode = (mode === "auto" || mode === "off") &&
    fields.permission_mode === mode && fields.bypass_permissions !== true &&
    fields.confirm_tool_calls !== true;
  return {
    ...rest,
    permission_mode: keepMode ? mode : "ask",
    sandbox_level: fields.sandbox_level === "low" && live.sandboxLevel === "low" ? "low" : "high",
    bypass_permissions: false,
    ...(keepMode ? {} : { confirm_tool_calls: true }),
  };
}

/** A session turn's request body from chat's builders. Drops what ties it to a chat (thread id, Max
 *  Tokens) and the history's own `rolling` flag, which rides in the extras, not the body. */
export function sessionRequestBody(parts: {
  replay: { rolling?: boolean } & Record<string, unknown>;
  extras: Record<string, unknown>;
  reasoning: Record<string, unknown>;
  policy: SessionPolicy;
  seed: number | null | undefined;
}): Record<string, unknown> {
  const { rolling: _rolling, ...replay } = parts.replay;
  const { thread_id: _thread, max_tokens: _max, ...tools } = parts.extras;
  return withSessionPermissions({
    ...replay,
    ...tools,
    ...parts.reasoning,
    ...(typeof parts.seed === "number" ? { seed: parts.seed } : {}),
  }, parts.policy);
}

export const SESSION_PROMPT_ID = "session";
export const SESSION_TURNS = 4;

/** Conversations whose turns build on each other, so each turn re-sends a longer history. */
export const SESSION_THREADS: readonly (readonly string[])[] = [
  [
    "I'm planning a small vegetable garden on a 3 by 4 metre plot that gets about six hours of sun. What should I grow in the first season?",
    "Lay that out as a planting plan: which crop goes in which part of the plot, and why.",
    "How should I water it through a hot, dry July without wasting water?",
    "Turn the whole plan into a short checklist I can print and pin up in the shed.",
  ],
  [
    "I run a small bakery and want to start selling online. What are the first decisions I need to make?",
    "Of those, which matter most if I only have about ten hours a week to spend on it?",
    "Draft a short, friendly announcement for my regulars about the new online orders.",
    "Now list the questions customers are most likely to ask, with a one-line answer to each.",
  ],
  [
    "Explain how a hash map works, the way you'd explain it to a new programmer.",
    "What happens when two keys land in the same bucket, and how do real implementations handle it?",
    "When would you pick a sorted tree map over a hash map instead?",
    "Sum up the trade-offs we've covered in a small comparison table.",
  ],
  [
    "I'm training for my first 10 km run in eight weeks and can run about 3 km now. Where do I start?",
    "Write out the first two weeks day by day, with rest days.",
    "What should I eat the evening before a long run and on the morning of the race?",
    "Make the full eight weeks into a compact table I can stick on the fridge.",
  ],
];

export const PROMPT_SETS: PromptSet[] = [
  {
    id: "chat",
    name: "Everyday chat",
    hint: "Short questions, short answers",
    prompts: [
      "Explain how a refrigerator keeps food cold, in plain language, in about two paragraphs.",
      "What are three good habits for keeping a small vegetable garden healthy through a hot summer?",
      "I have eggs, spinach, rice and a lemon. Suggest a simple dinner and walk me through making it.",
      "Why does the sky look red at sunset but blue at noon? Keep it friendly and concrete.",
      "Give me a gentle plan for getting back into running after a year off, week by week for a month.",
    ],
  },
  {
    id: "code",
    name: "Code",
    hint: "Structured, repetitive output",
    prompts: [
      "Write a Python function that parses a CSV file of orders (id, customer, amount, date) and returns total spend per customer per month. Include type hints and a short docstring.",
      "Implement a small LRU cache class in TypeScript with get, set and a max size, plus three example usages.",
      "Write a bash script that finds every .log file older than 7 days under a directory, compresses it with gzip, and prints a summary of the space saved.",
      "Write a SQL schema for a library: books, authors (many-to-many), members and loans, then a query listing overdue loans with member names.",
      "Write a Rust function that reads a text file and returns the ten most common words with their counts, ignoring case and punctuation.",
    ],
  },
  {
    id: "writing",
    name: "Long-form writing",
    hint: "Open-ended prose",
    prompts: [
      "Write a short story of about 400 words about a lighthouse keeper who finds a message in a bottle addressed to them.",
      "Write a detailed product description for a waterproof hiking backpack, covering materials, capacity, comfort and who it is for.",
      "Write a blog post introduction and outline on why learning to cook at home saves money and time.",
      "Describe a busy morning market in a coastal town, using all five senses, in about 350 words.",
      "Write a thoughtful letter from a grandparent to a grandchild starting university, full of practical advice.",
    ],
  },
  {
    id: SESSION_PROMPT_ID,
    name: "Chat session",
    hint: "What chat sends, with its tools and settings, over a history that grows each turn",
    prompts: SESSION_THREADS.map((thread) => thread[0]),
  },
];

export const CUSTOM_PROMPT_ID = "custom";

// Keep empty editor slots and typed line endings until the runner trims them.
export function splitCustomPrompts(value: string): string[] {
  return value.split(/\r?\n[ \t]*---+[ \t]*\r?\n/);
}

export function promptsFor(setId: string, custom: string): string[] {
  if (setId === CUSTOM_PROMPT_ID) {
    const lines = splitCustomPrompts(custom)
      .map((p) => p.trim())
      .filter(Boolean);
    return lines.length ? lines : [];
  }
  return (
    PROMPT_SETS.find((s) => s.id === setId)?.prompts ?? PROMPT_SETS[0].prompts
  );
}


export interface RunResult {
  variant: string;
  rep: number;
  warmup: boolean;
  promptIndex: number;
  /** Server decode rate (llama-server timings.predicted_per_second). */
  tps: number | null;
  promptTps: number | null;
  promptTokens: number | null;
  genTokens: number | null;
  ttftMs: number | null;
  wallMs: number;
  /** Client-side decode rate, the stand-in when the server sent no timings. */
  clientTps: number | null;
  draftN: number | null;
  draftAccepted: number | null;
  loadMs: number | null;
  /** When the reply ended, epoch ms. With wallMs it places the request inside its rep. */
  at: number;
  /** Requests in flight together in this run (a parallel row's slot count), and which one this is. */
  streams?: number | null;
  stream?: number | null;
  turn?: number | null;
  /** Tools a chat-session turn ran, comma-joined; its first token waited on them, so TTFT leaves it out. */
  tools?: string | null;
  /** Prompt tokens llama-server reused from its cache (timings.cache_n). */
  cachedTokens?: number | null;
}

export type VariantState =
  "queued" | "loading" | "running" | "done" | "skipped" | "error" | "cancelled";

export interface VariantOutcome {
  label: string;
  state: VariantState;
  reason?: string;
  served?: Record<string, unknown>;
}

export interface RunMeta {
  gpu?: string | null;
  vramGb?: number | null;
  backend?: string | null;
  /** The GPU runtime torch was built against, e.g. "ROCm 7.1" or "CUDA 12.8". */
  runtime?: string | null;
  llamaTag?: string | null;
  studioVersion?: string | null;
  /** platform.platform(): "Windows-11-10.0.26200", "Linux-6.8...", "macOS-15.3-arm64". */
  os?: string | null;
  cpuThreads?: number | null;
  ramGb?: number | null;
  /** Other generations the server took while this sweep held it; they share its slots and GPU. */
  outsideRequests?: number | null;
  /** What chat had on for a chat-session run, as its first turn sent it. */
  chat?: ChatFeatures | null;
}

export interface ChatFeatures {
  /** enabled_tools as sent; empty when tools were off. */
  tools: string[];
  mcp: boolean;
  rag: boolean;
  /** "off", "on" or the effort level; null when the model has no reasoning switch. */
  reasoning: string | null;
  systemPrompt: boolean;
  permissionMode: string | null;
  /** Chat's fixed seed, which turns llama-server's prompt cache off; null when chat draws one per request. */
  seed?: number | null;
}

export interface BenchConfig {
  sweep: SweepKind;
  /** The model to benchmark when it is not the one chat has loaded (any kind of run). */
  tuneModel?: string | null;
  tuneVariant?: string | null;
  variants: Variant[];
  baseline: string | null;
  promptSet: string;
  customPrompt: string;
  rotatePrompts: boolean;
  maxTokens: number;
  warmup: number;
  repetitions: number;
  temperature: number;
  seed: number;
  restoreAfter: boolean;
}

/** One Run Settings value from chat, as the page and the export print it. */
export interface BaseSetting {
  field: string;
  label: string;
  value: string;
}

export interface BenchRun {
  id: string;
  createdAt: number;
  finishedAt: number | null;
  model: string;
  ggufVariant: string | null;
  kv: string | null;
  context: number | null;
  config: BenchConfig;
  meta: RunMeta;
  /** Chat's Run Settings when the sweep started: every row loads these plus its own overrides. */
  base?: BaseSetting[];
  outcomes: VariantOutcome[];
  results: RunResult[];
}

export interface AggRow {
  label: string;
  family: Family;
  mean: number;
  min: number;
  max: number;
  n: number;
  pct: number | null;
  /** The gap to the baseline is inside the two rows' run-to-run spread (see `tied`). */
  tie: boolean;
  /** What this row's draft counts can't say on their own (see `drafterNote`); empty for most rows. */
  draftNote: string;
  isBaseline: boolean;
  ttftMs: number | null;
  loadMs: number | null;
  acceptRate: number | null;
  /** The basis under acceptRate: tokens drafted and accepted, and how many completions drafted at all. */
  drafted: number;
  accepted: number;
  draftingRuns: number;
  completions: number;
  /** Completions are chat-session turns, not single prompts. */
  byTurn: boolean;
  /** The first measured run, which the ngram cache has not seen yet. */
  first: number | null;
  clientOnly: boolean;
  /** Most requests this row had in flight at once. */
  streams: number;
  /** In a run with concurrent rows, `mean` is all streams' tokens over wall time and this is one stream's decode rate. */
  perStream: number | null;
}

function mean(xs: number[]): number | null {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
}

function finite(x: number | null): x is number {
  return x !== null && Number.isFinite(x);
}

/** The server's own rate per variant; the client rate stands in when timings are missing, and the row says so. */
export function aggregate(
  results: RunResult[],
  variants: Variant[],
  baseline: string | null,
): AggRow[] {
  const byLabel = new Map<string, RunResult[]>();
  for (const r of results) {
    if (r.warmup) continue;
    const list = byLabel.get(r.variant) ?? [];
    list.push(r);
    byLabel.set(r.variant, list);
  }
  const known = new Map(variants.map((v) => [v.label, v]));
  // With streams in flight together, count every stream's tokens over the run's wall time.
  const concurrent = isConcurrent(results, variants);
  const rows: AggRow[] = [];
  for (const [label, list] of byLabel) {
    list.sort((a, b) => a.rep - b.rep);
    const server = list.map((r) => r.tps).filter(finite);
    // Per completion, not per row, so one run without timings stays in the mean.
    const rates = list.map((r) => r.tps ?? r.clientTps).filter(finite);
    if (!rates.length) continue;
    // Total tokens over total decode time, so a run that stopped early weighs what it decoded.
    let tokens = 0;
    let seconds = 0;
    for (const r of list) {
      const rate = r.tps ?? r.clientTps;
      if (!finite(rate) || rate <= 0) continue;
      const n = r.genTokens && r.genTokens > 0 ? r.genTokens : 1;
      tokens += n;
      seconds += n / rate;
    }
    const decodeRate = seconds > 0 ? tokens / seconds : (mean(rates) ?? 0);
    let throughput: number | null = null;
    if (concurrent) {
      // An unknown token count drops the rep.
      let totalTokens = 0;
      let totalMs = 0;
      for (const rep of new Set(list.map((r) => r.rep))) {
        const inRep = list.filter((r) => r.rep === rep);
        if (inRep.some((r) => r.genTokens === null)) continue;
        for (const r of inRep) totalTokens += r.genTokens ?? 0;
        totalMs += repSpanMs(inRep);
      }
      throughput = totalMs > 0 ? (totalTokens / totalMs) * 1000 : null;
      // One stream's decode rate is not a concurrent row's throughput: no countable rep, no row.
      if (throughput === null) continue;
    }
    // Per rep: its turns and streams are one sample.
    const perRep = [...new Set(list.map((r) => r.rep))]
      .map((rep) => repRate(list.filter((r) => r.rep === rep), concurrent))
      .filter(finite);
    const shown = perRep.length ? perRep : rates;
    const drafts = list.reduce((a, r) => a + (r.draftN ?? 0), 0);
    const accepted = list.reduce((a, r) => a + (r.draftAccepted ?? 0), 0);
    const variant = known.get(label);
    rows.push({
      label,
      family: variant ? familyOf(variant.load) : "other",
      mean: throughput ?? decodeRate,
      min: Math.min(...shown),
      max: Math.max(...shown),
      n: shown.length,
      pct: null,
      tie: false,
      draftNote: "",
      isBaseline: baseline !== null && label === baseline,
      ttftMs: mean(list.filter((r) => !r.tools).map((r) => r.ttftMs).filter(finite)),
      loadMs: mean(
        results
          .filter((r) => r.variant === label)
          .map((r) => r.loadMs)
          .filter(finite),
      ),
      acceptRate: drafts > 0 ? accepted / drafts : null,
      drafted: drafts,
      accepted,
      draftingRuns: list.filter((r) => (r.draftN ?? 0) > 0).length,
      completions: list.length,
      byTurn: list.some((r) => r.turn !== null && r.turn !== undefined),
      first: shown[0] ?? null,
      clientOnly: server.length === 0,
      streams: Math.max(1, ...list.map((r) => r.streams ?? 1)),
      perStream: throughput !== null ? decodeRate : null,
    });
  }
  const base = rows.find((r) => r.isBaseline);
  if (base && base.mean > 0) {
    for (const r of rows) {
      if (r.isBaseline) continue;
      r.pct = ((r.mean - base.mean) / base.mean) * 100;
      r.tie = tied(r, base);
    }
  }
  for (const r of rows) r.draftNote = drafterNote(r, rows);
  rows.sort((a, b) => b.mean - a.mean);
  return rows;
}

export function headline(rows: AggRow[]): string | undefined {
  const base = rows.find((r) => r.isBaseline);
  const others = rows.filter((r) => !r.isBaseline);
  if (others.length === 0) return undefined;
  const best = others[0];
  if (!base) return `${best.label} is fastest at ${fmtRate(best.mean)}.`;
  if (best.mean <= base.mean)
    return `Nothing beats ${inSentence(base.label)} on this model.`;
  if (best.tie)
    return `Nothing clearly beats ${inSentence(base.label)}: the fastest rows are inside its run-to-run spread.`;
  const beat = others.filter((r) => r.mean > base.mean && !r.tie).length;
  const x = best.mean / base.mean;
  return `${best.label} runs ${x.toFixed(x >= 10 ? 0 : 1)}× ${inSentence(base.label)}. ${beat} of ${others.length} settings beat it.`;
}

export interface Highlights {
  best: AggRow | null;
  tiedWith: AggRow | null;
  baseline: AggRow | null;
  speedup: number | null;
  bestAccept: AggRow | null;
}

export function highlights(
  rows: AggRow[],
  config: { sweep: SweepKind; variants: Variant[] },
): Highlights {
  const baseline = rows.find((r) => r.isBaseline) ?? null;
  const others = rows.filter((r) => !r.isBaseline);
  const top = bestOf(rows, config);
  const speedup = speedupOver(top?.best ?? null, others[0] ?? null, baseline);
  const withAccept = others.filter((r) => r.acceptRate !== null);
  const bestAccept = withAccept.length
    ? withAccept.reduce((a, b) =>
        (b.acceptRate ?? 0) > (a.acceptRate ?? 0) ? b : a,
      )
    : null;
  return {
    best: top?.best ?? null,
    tiedWith: top?.tiedWith ?? null,
    baseline,
    speedup,
    bestAccept,
  };
}

/** The ngram-cache signature: a steady state over 1.5× the first measured run. */
export function rampingRows(rows: AggRow[]): AggRow[] {
  return rows.filter(
    (r) =>
      r.first !== null &&
      r.n >= 3 &&
      r.max > r.first * 1.5 &&
      r.family !== "off",
  );
}

export interface RunPoint {
  seq: number;
  warmup: boolean;
  value: number;
}
export interface RunSeries {
  label: string;
  family: Family;
  points: RunPoint[];
}

/** Tokens a completion generated: llama-server's timings, else the usage chunk, so a reply without
 *  timings still counts toward throughput. Neither means unknown: a streamed-delta count is chunks. */
export function completionTokens(timings: Record<string, unknown>, usageTokens: number | null): number | null {
  const n = timings.predicted_n;
  if (typeof n === "number" && Number.isFinite(n)) return n;
  return typeof usageTokens === "number" && Number.isFinite(usageTokens) && usageTokens > 0 ? usageTokens : null;
}

/** Below this, or below a fifth of the fastest row so far, a row is spilling, not running. */
const FLOOR_TPS = 2;
const FLOOR_FRACTION = 0.2;

/** Whether a measured rate means the row spilled out of VRAM; `fastest` 0 skips the relative floor.
 *  `decode` is the speed without the prompt, when `rate` counts it. */
export function spilled(rate: number, warmup: boolean, fastest: number, decode = rate): boolean {
  if (!(rate > 0)) return false;
  return (decode > 0 && decode < FLOOR_TPS) || (!warmup && fastest > 0 && rate < fastest * FLOOR_FRACTION);
}

/** Why a crawling row was stopped. One that keeps part of the model in RAM is slow by design. */
export function tooSlowReason(rate: number, load: VariantLoad): string {
  const ran = `ran at ${rate.toFixed(1)} tok/s`;
  const demand = offloadDemand(load);
  return demand !== null && demand < 999_000
    ? `${ran}, too slow to use with this much of the model in RAM, so it was stopped`
    : `${ran}, which usually means it spilled out of VRAM. Stopped to keep the machine responsive`;
}

/** A parallel slots sweep, told by its rows: the ones with several streams may all have failed. */
function isConcurrent(results: RunResult[], variants: Variant[]): boolean {
  return (
    variants.some((v) => v.load.n_parallel !== undefined) ||
    results.some((r) => !r.warmup && (r.streams ?? 1) > 1)
  );
}

/** How long a rep's requests took, first start to last end, so streams that start late or pause
 *  between turns don't count as running together. Never under the slowest stream's own turns. */
function repSpanMs(list: RunResult[]): number {
  const walls = new Map<number, number>();
  for (const r of list) walls.set(r.stream ?? 0, (walls.get(r.stream ?? 0) ?? 0) + r.wallMs);
  const start = Math.min(...list.map((r) => r.at - r.wallMs));
  const end = Math.max(...list.map((r) => r.at));
  return Math.max(0, end - start, ...walls.values());
}

/** One rep's rate, counted as the row is: every stream's tokens over the rep's span when the run
 *  is concurrent, else tokens over decode time. */
export function repRate(list: RunResult[], concurrent: boolean): number | null {
  if (concurrent) {
    if (list.some((r) => r.genTokens === null)) return null;
    let tokens = 0;
    for (const r of list) tokens += r.genTokens ?? 0;
    const wall = repSpanMs(list);
    return wall > 0 ? (tokens / wall) * 1000 : null;
  }
  let tokens = 0;
  let seconds = 0;
  for (const r of list) {
    const rate = r.tps ?? r.clientTps;
    if (!finite(rate) || rate <= 0) continue;
    const n = r.genTokens && r.genTokens > 0 ? r.genTokens : 1;
    tokens += n;
    seconds += n / rate;
  }
  return seconds > 0 ? tokens / seconds : null;
}

export function runSeries(
  results: RunResult[],
  variants: Variant[],
): RunSeries[] {
  const out: RunSeries[] = [];
  const concurrent = isConcurrent(results, variants);
  for (const v of variants) {
    // A rep can hold several records (a session's turns, a parallel row's streams): one point per rep.
    const reps = new Map<number, RunResult[]>();
    for (const r of results) {
      if (r.variant !== v.label) continue;
      reps.set(r.rep, [...(reps.get(r.rep) ?? []), r]);
    }
    const points: RunPoint[] = [];
    for (const [rep, list] of [...reps.entries()].sort(([a], [b]) => a - b)) {
      const value = repRate(list, concurrent);
      if (value === null) continue;
      points.push({ seq: rep + 1, warmup: list[0].warmup, value });
    }
    if (points.length)
      out.push({ label: v.label, family: familyOf(v.load), points });
  }
  return out;
}

export interface DepthPoint {
  n: number;
  mean: number;
  min: number;
  max: number;
  label: string;
}
export interface DepthSeries {
  family: Family;
  points: DepthPoint[];
}

export function depthSeries(
  rows: AggRow[],
  variants: Variant[],
): DepthSeries[] {
  const byFamily = new Map<Family, DepthPoint[]>();
  for (const r of rows) {
    const load = variants.find((v) => v.label === r.label)?.load;
    const n = load?.spec_draft_n_max;
    if (r.family === "off" || typeof n !== "number") continue;
    // Plain rows only: tuned ngram and draft-cache variants share their depth.
    if (load?.llama_extra_args?.length || load?.spec_draft_cache_type) continue;
    const list = byFamily.get(r.family) ?? [];
    list.push({ n, mean: r.mean, min: r.min, max: r.max, label: r.label });
    byFamily.set(r.family, list);
  }
  const out: DepthSeries[] = [];
  for (const family of FAMILIES) {
    const points = byFamily.get(family);
    if (points && points.length > 1)
      out.push({ family, points: points.sort((a, b) => a.n - b.n) });
  }
  return out;
}


export function fmtRate(x: number): string {
  return `${x >= 100 ? x.toFixed(0) : x.toFixed(1)} tok/s`;
}

export function fmtPct(p: number | null): string {
  if (p === null) return "";
  const n = Math.round(p);
  return n < 0 ? `\u2212${-n}%` : `${n > 0 ? "+" : ""}${n}%`;
}

export interface RunProgress {
  /** The row being loaded or measured, and its place in the queue. */
  current: string | null;
  index: number;
  /** Generations finished, of all the run will do. */
  done: number;
  total: number;
  fraction: number;
}

export function runProgress(run: BenchRun): RunProgress {
  const perRow = run.config.warmup + run.config.repetitions;
  // Counted in reps: a session's turns and a parallel row's streams share one.
  const reps = (label?: string) =>
    new Set(
      run.results
        .filter((r) => label === undefined || r.variant === label)
        .map((r) => `${r.variant}\u0000${r.rep}`),
    ).size;
  // A row that stopped early still owes the reps it never ran.
  const settled = run.outcomes
    .filter((o) => o.state === "skipped" || o.state === "error")
    .reduce((n, o) => n + Math.max(0, perRow - reps(o.label)), 0);
  const index = run.outcomes.findIndex(
    (o) => o.state === "loading" || o.state === "running",
  );
  const done = reps();
  const total = run.config.variants.length * perRow;
  return {
    current: run.outcomes[index]?.label ?? null,
    index,
    done,
    total,
    fraction: total ? Math.min(1, (done + settled) / total) : 0,
  };
}

/** The runner's progress line without the row's name, which sits right above it. */
export function stepText(progress: string, label: string): string {
  if (progress === `Loading ${label}`) return "Loading the model";
  const prefix = `${label} · `;
  if (!progress.startsWith(prefix)) return progress;
  const step = progress.slice(prefix.length).replace("/", " of ");
  return step.charAt(0).toUpperCase() + step.slice(1);
}

/** From the pace so far. Nothing until a tenth is done, when a first load no longer skews it. */
export function timeLeft(elapsedMs: number, fraction: number): string | null {
  if (fraction < 0.1 || fraction >= 1) return null;
  const sec = ((elapsedMs / fraction) * (1 - fraction)) / 1000;
  if (sec < 60) return "Under a minute left";
  const min = Math.round(sec / 60);
  return min < 60
    ? `About ${min} min left`
    : `About ${Math.round(min / 6) / 10} hr left`;
}

export function fmtMs(ms: number | null): string {
  if (ms === null) return "";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export function modelShort(path: string | null | undefined): string {
  const s = String(path ?? "").trim();
  const tail = s.split(/[\\/]/).filter(Boolean).pop() ?? s;
  return tail.replace(/-GGUF$/i, "").replace(/\.gguf$/i, "");
}

export function variedFields(variants: Variant[]): Set<string> {
  const pinned = pinnedFields(variants);
  const out = new Set<string>();
  for (const v of variants)
    for (const k of Object.keys(v.load)) if (!pinned.has(k)) out.add(k);
  // The drafting pair moves together: a mode row resets the depth too.
  if (out.has("speculative_type")) out.add("spec_draft_n_max");
  return out;
}

/** Fields every row sets to the same value (the offload sweep's context), by value. */
export function pinnedFields(variants: Variant[]): Map<string, string> {
  const out = new Map<string, string>();
  if (variants.length < 2) return out;
  const [first, ...rest] = variants;
  for (const [k, v] of Object.entries(first.load)) {
    const same = rest.every(
      (r) =>
        k in r.load &&
        JSON.stringify((r.load as Record<string, unknown>)[k]) === JSON.stringify(v),
    );
    if (same && v !== null && v !== undefined) out.set(k, String(v));
  }
  return out;
}

/** Chat's settings as one footer line; the ones this sweep varies read "varied". */
export function baseLine(
  base: BaseSetting[] | undefined,
  variants: Variant[],
): string {
  if (!base?.length) return "";
  const varied = variedFields(variants);
  const pinned = pinnedFields(variants);
  return base
    .map((b) => {
      if (varied.has(b.field)) return `${b.label} varied`;
      const p = pinned.get(b.field);
      return p === undefined ? `${b.label} ${b.value}` : `${b.label} ${p} (pinned)`;
    })
    .join(" · ");
}

const BACKEND_NAME: Record<string, string> = {
  cuda: "CUDA",
  rocm: "ROCm",
  vulkan: "Vulkan",
  metal: "Metal",
  cpu: "CPU",
  sycl: "SYCL",
};

export function ctxNote(run: Pick<BenchRun, "config" | "context">): string {
  if (variedFields(run.config.variants).has("max_seq_length")) return "ctx varied";
  const pinned = pinnedFields(run.config.variants).get("max_seq_length");
  if (pinned) return `ctx ${fmtTokens(Number(pinned))}`;
  return run.context ? `ctx ${fmtTokens(run.context)}` : "";
}

/** Every queued row ran to an end (measured, skipped or failed); false when a Stop cut it short. */
export function ranToEnd(run: Pick<BenchRun, "outcomes">): boolean {
  return run.outcomes.every(
    (o) => o.state === "done" || o.state === "skipped" || o.state === "error",
  );
}

/** A row's name mid-sentence: "1.9× speculation off", but "1.2× Auto fit". */
export function inSentence(label: string): string {
  return label.startsWith("Speculation ") ? label.toLowerCase() : label;
}

/** What ran, where and on which build: the chart's footer and the export's provenance. */
export function footerLines(run: BenchRun): string[] {
  const c = run.config;
  const what = [
    `${modelShort(run.model)}${run.ggufVariant ? ` ${run.ggufVariant}` : ""}`,
    run.kv ? `KV ${run.kv}` : "",
    ctxNote(run),
    `${c.repetitions} measured run${c.repetitions === 1 ? "" : "s"} per setting${c.warmup ? ` (+${c.warmup} warm-up)` : ""}`,
    `${c.maxTokens} max tokens`,
    c.rotatePrompts ? "prompts rotated" : "one prompt repeated",
  ].filter(Boolean);
  const m = run.meta;
  const machine = [
    m.gpu ? `${m.gpu}${m.vramGb ? ` ${Math.round(m.vramGb)} GB` : ""}` : "",
    m.backend ? (BACKEND_NAME[m.backend.toLowerCase()] ?? m.backend) : "",
    m.runtime ?? "",
    osShort(m.os),
    m.cpuThreads ? `${m.cpuThreads} threads` : "",
    m.ramGb ? `${Math.round(m.ramGb)} GB RAM` : "",
  ].filter(Boolean);
  const build = [
    m.llamaTag ? `llama.cpp ${m.llamaTag}` : "",
    m.studioVersion ? `Unsloth ${m.studioVersion}` : "",
    new Date(run.createdAt).toISOString().slice(0, 10),
  ].filter(Boolean);
  return [
    what.join(" · "),
    baseLine(run.base, run.config.variants),
    machine.join(" · "),
    build.join(" · "),
    outsideNote(run),
  ].filter(Boolean);
}

export function outsideNote(run: Pick<BenchRun, "meta">): string {
  const n = run.meta.outsideRequests ?? 0;
  return n > 0
    ? `${n} other request${n === 1 ? "" : "s"} reached the server during this run, so some rows may read slow`
    : "";
}

/** The same facts as the footer, one a row, for the Details list. */
export function runDetails(run: BenchRun): { label: string; value: string }[] {
  const { config: c, meta: m } = run;
  const backend = m.backend
    ? (BACKEND_NAME[m.backend.toLowerCase()] ?? m.backend)
    : "";
  const runtime = m.runtime ?? "";
  const rows: [string, string][] = [
    ["Model", [modelShort(run.model), run.ggufVariant].filter(Boolean).join(" ")],
    ["Context", ctxNote(run).replace(/^ctx /, "")],
    ["KV cache", run.kv ?? ""],
    [
      "Prompt",
      c.promptSet === CUSTOM_PROMPT_ID
        ? "Your own"
        : (PROMPT_SETS.find((p) => p.id === c.promptSet)?.name ?? c.promptSet),
    ],
    [
      "Each row",
      `${c.repetitions} run${c.repetitions === 1 ? "" : "s"}${c.warmup ? ` + ${c.warmup} warm-up` : ""}`,
    ],
    ["Max tokens", c.maxTokens.toLocaleString()],
    ["GPU", m.gpu ? `${m.gpu}${m.vramGb ? ` ${Math.round(m.vramGb)} GB` : ""}` : ""],
    ["Backend", runtime.startsWith(backend) ? runtime : [backend, runtime].filter(Boolean).join(" · ")],
    [
      "System",
      [
        osShort(m.os),
        m.cpuThreads ? `${m.cpuThreads} threads` : "",
        m.ramGb ? `${Math.round(m.ramGb)} GB RAM` : "",
      ]
        .filter(Boolean)
        .join(" · "),
    ],
    ["llama.cpp", m.llamaTag ?? ""],
    ["Unsloth", m.studioVersion ?? ""],
    ["Ran", new Date(run.createdAt).toLocaleString()],
  ];
  return rows.filter(([, v]) => v).map(([label, value]) => ({ label, value }));
}

/** Rows left out for the same reason share one line. */
export function groupReasons(
  rows: { label: string; reason?: string | null }[],
): { labels: string[]; reason: string }[] {
  const groups = new Map<string, string[]>();
  for (const r of rows) {
    const reason = r.reason ?? "";
    groups.set(reason, [...(groups.get(reason) ?? []), r.label]);
  }
  return [...groups].map(([reason, labels]) => ({ labels, reason }));
}

/** "Windows-11-10.0.26200" reads as "Windows 11 (10.0.26200)"; Linux keeps its kernel, macOS its version. */
export function osShort(os: string | null | undefined): string {
  if (!os) return "";
  const win = /^Windows-(\d+)-([\d.]+)/.exec(os);
  if (win) return `Windows ${win[1]} (${win[2]})`;
  const mac = /^macOS-([\d.]+)-(\w+)/.exec(os);
  if (mac) return `macOS ${mac[1]} ${mac[2]}`;
  const linux = /^Linux-([\d.]+[^-]*)/.exec(os);
  if (linux) return `Linux ${linux[1]}`;
  return os;
}

/** "58% · 55/95 drafted, 2 of 12 turns": a row that rarely drafts must not read like one that always does. */
export function acceptText(r: AggRow): string {
  if (r.acceptRate === null) return "";
  const unit = r.byTurn ? "turns" : r.completions === 1 ? "run" : "runs";
  return `${Math.round(r.acceptRate * 100)}% · ${r.accepted}/${r.drafted} drafted, ${r.draftingRuns} of ${r.completions} ${unit}`;
}

/** "baseline", "+12%", or "tie (+3%)" when the gap is inside the run-to-run spread. */
export function vsBaselineText(r: AggRow): string {
  if (r.isBaseline) return "baseline";
  const pct = fmtPct(r.pct);
  return r.tie ? `tie (${pct})` : pct;
}

/** Every ngram-only row drafted nothing. llama-server leaves draft_n out of timings when a request
 *  drafted no tokens, so a server-timed row with no drafts really drafted none. */
export function ngramIdle(rows: AggRow[]): boolean {
  const ngram = rows.filter((r) => r.family === "ngram");
  return (
    ngram.length > 0 && ngram.every((r) => !r.clientOnly && r.drafted === 0)
  );
}

/** llama-server reports one draft count for every drafter together, so the split is never shown. */
export function drafterNote(r: AggRow, rows: AggRow[]): string {
  if (r.family !== "mtp+ngram") return "";
  if (ngramIdle(rows))
    return "ngram drafted nothing on these prompts; this row measures MTP plus the ngram lookup cost";
  return "drafted and accepted count MTP and ngram together; llama-server doesn't split them";
}

/** The sweep's note when ngram rows ran and never drafted. */
export function ngramIdleNote(run: Pick<BenchRun, "config">, rows: AggRow[]): string {
  if (!ngramIdle(rows)) return "";
  const hint =
    run.config.promptSet === "code"
      ? "These code prompts didn't repeat enough for it to fire."
      : "The Code prompt set shows what it can do.";
  return `Ngram drafted nothing in this sweep. It only helps when the output repeats text already in the context (code edits, quoting, structured output). ${hint}`;
}

export function chatFeaturesText(f: ChatFeatures): string {
  const parts = [
    f.tools.length ? `tools ${f.tools.join(", ")}` : "tools off",
    ...(f.mcp ? ["MCP on"] : []),
    ...(f.rag ? ["documents on"] : []),
    ...(f.reasoning ? [`thinking ${f.reasoning}`] : []),
    f.systemPrompt ? "system prompt on" : "no system prompt",
    ...(f.permissionMode ? [`permissions ${f.permissionMode}`] : []),
    // 4294967295 is llama.cpp's "draw one", not a pin.
    ...(typeof f.seed === "number" && f.seed !== 0xffffffff
      ? [`seed ${f.seed}, prompt cache off (fixed seed)`]
      : []),
  ];
  return parts.join(" · ");
}

/** The same for one line of the setup card, where the tools' names don't fit. */
export function chatFeaturesShort(f: ChatFeatures): string {
  const n = f.tools.length;
  return [
    n ? `${n} tool${n === 1 ? "" : "s"}` : "No tools",
    ...(f.mcp ? ["MCP"] : []),
    ...(f.rag ? ["documents"] : []),
    ...(f.reasoning ? [`thinking ${f.reasoning}`] : []),
  ].join(" · ");
}

export interface TurnStat {
  turn: number;
  toolRuns: number;
  ttftMs: number | null;
  promptTps: number | null;
  promptTokens: number | null;
  cachedTokens: number | null;
  decodeTps: number | null;
}

/** Per chat-session turn, over measured runs: how first-token time and prefill move as history grows. */
export function sessionTurns(results: RunResult[]): TurnStat[] {
  const byTurn = new Map<number, RunResult[]>();
  for (const r of results) {
    if (r.warmup || r.turn === null || r.turn === undefined) continue;
    byTurn.set(r.turn, [...(byTurn.get(r.turn) ?? []), r]);
  }
  const avg = (xs: (number | null | undefined)[]) => mean(xs.filter((x): x is number => finite(x ?? null)));
  return [...byTurn.entries()]
    .sort(([a], [b]) => a - b)
    .map(([turn, list]) => {
      let tokens = 0;
      let seconds = 0;
      for (const r of list) {
        const rate = r.tps ?? r.clientTps;
        if (!finite(rate) || rate <= 0) continue;
        const n = r.genTokens && r.genTokens > 0 ? r.genTokens : 1;
        tokens += n;
        seconds += n / rate;
      }
      const promptTokens = avg(list.map((r) => r.promptTokens));
      const cachedTokens = avg(list.map((r) => r.cachedTokens));
      return {
        turn,
        toolRuns: list.filter((r) => r.tools).length,
        ttftMs: avg(list.filter((r) => !r.tools).map((r) => r.ttftMs)),
        promptTps: avg(list.map((r) => r.promptTps)),
        promptTokens: promptTokens === null ? null : Math.round(promptTokens),
        cachedTokens: cachedTokens === null ? null : Math.round(cachedTokens),
        decodeTps: seconds > 0 ? tokens / seconds : null,
      };
    });
}

export function toMarkdown(run: BenchRun, rows: AggRow[]): string {
  const lines = [
    `### ${SWEEP_TITLE[run.config.sweep]} · ${modelShort(run.model)}`,
    "",
  ];
  const concurrent = rows.some((r) => r.perStream !== null);
  lines.push(
    concurrent
      ? "| Setting | Throughput, all streams | Per stream | vs baseline | Runs | TTFT | Load | Draft accept |"
      : "| Setting | Throughput | vs baseline | Runs | TTFT | Load | Draft accept |",
    concurrent ? "|---|---|---|---|---|---|---|---|" : "|---|---|---|---|---|---|---|",
  );
  for (const r of rows) {
    const spread = r.n > 1 ? ` (${r.min.toFixed(1)}–${r.max.toFixed(1)})` : "";
    const label = r.clientOnly ? `${r.label} *(client-timed)*` : r.label;
    const each = concurrent ? ` ${r.perStream === null ? "" : `${r.perStream.toFixed(1)} tok/s × ${r.streams}`} |` : "";
    lines.push(
      `| ${label} | ${r.mean.toFixed(1)} tok/s${spread} |${each} ${vsBaselineText(r)} | ${r.n} | ${fmtMs(r.ttftMs)} | ${fmtMs(r.loadMs)} | ${
        [acceptText(r), r.draftNote].filter(Boolean).join("; ")
      } |`,
    );
  }
  const idle = ngramIdleNote(run, rows);
  if (idle) lines.push("", idle);
  const turns = sessionTurns(run.results);
  if (turns.length) {
    lines.push(
      "",
      "Per chat-session turn (every row, measured runs):",
      "",
      "| Turn | TTFT, no tool | Prompt tok/s | Prompt tokens run | Cached tokens | Decode tok/s | Runs with a tool |",
      "|---|---|---|---|---|---|---|",
      ...turns.map(
        (t) =>
          `| ${t.turn + 1} | ${fmtMs(t.ttftMs)} | ${t.promptTps === null ? "" : t.promptTps.toFixed(0)} | ${t.promptTokens ?? ""} | ${t.cachedTokens ?? ""} | ${t.decodeTps === null ? "" : t.decodeTps.toFixed(1)} | ${t.toolRuns} |`,
      ),
    );
    const chat = run.meta.chat;
    if (chat) lines.push("", `Chat settings sent: ${chatFeaturesText(chat)}.`);
  }
  const skipped = run.outcomes.filter(
    (o) => o.state === "skipped" || o.state === "error",
  );
  if (skipped.length) {
    lines.push(
      "",
      ...skipped.map(
        (o) => `- ${o.label}: ${o.state}${o.reason ? `, ${o.reason}` : ""}`,
      ),
    );
  }
  if (run.base?.length) {
    const varied = variedFields(run.config.variants);
    lines.push(
      "",
      "<details><summary>Settings from chat</summary>",
      "",
      "| Setting | Value |",
      "|---|---|",
      ...run.base.map(
        (b) =>
          `| ${b.label} | ${varied.has(b.field) ? "*varied by this sweep*" : b.value} |`,
      ),
      "",
      "</details>",
    );
  }
  lines.push("", ...footerLines(run).map((l) => `_${l}_`));
  return lines.join("\n");
}

const CSV_COLS: (keyof RunResult)[] = [
  "variant",
  "rep",
  "warmup",
  "promptIndex",
  "tps",
  "promptTps",
  "promptTokens",
  "genTokens",
  "ttftMs",
  "wallMs",
  "clientTps",
  "draftN",
  "draftAccepted",
  "loadMs",
  "at",
  "streams",
  "stream",
  "turn",
  "tools",
  "cachedTokens",
];

function csvCell(v: unknown): string {
  if (v === null || v === undefined) return "";
  const s = String(v);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

const CSV_SERVED_COLS = [
  ["vramUsedGb", "vram_used_gb"],
  ["servedContext", "context_length"],
  ["servedSpec", "speculative_type_served"],
  ["servedDraftDepth", "spec_draft_n_max_served"],
  ["specFallback", "spec_fallback_reason"],
] as const;

export function toCsv(run: BenchRun): string {
  const served = new Map(run.outcomes.map((o) => [o.label, o.served ?? {}]));
  return [
    [...CSV_COLS, ...CSV_SERVED_COLS.map(([name]) => name)].join(","),
    ...run.results.map((r) => {
      const s = served.get(r.variant) ?? {};
      return [
        ...CSV_COLS.map((c) => csvCell(r[c])),
        ...CSV_SERVED_COLS.map(([, key]) => csvCell(s[key])),
      ].join(",");
    }),
  ].join("\n");
}
