// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Presets, prompts and the numbers behind the chart. Kept free of React and of `@/`
// imports so node --test can load it directly.

/** Load overrides one variant applies on top of the model's current load. */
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
/** The sweep picker's presets. Auto-tune is its own card, not a preset. */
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

export const SWEEP_TITLE: Record<SweepKind, string> = {
  spec: "Speculative decoding",
  draft: "MTP draft depth",
  ngram: "Ngram tuning",
  dspark: "DSpark tuning",
  kv: "KV cache type",
  context: "Context length",
  parallel: "Parallel slots",
  offload: "RAM offload",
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
  if (s.includes(",")) {
    const mtp = s.includes("mtp");
    const ngram = s.includes("ngram");
    if (mtp && ngram) return "mtp+ngram";
    if (mtp) return "mtp";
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

/** The presets behind the sweep picker. Labels double as row identities. */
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

/**
 * Auto fit, then manual placements from the least VRAM to the most, so the first out of
 * memory row lets the runner skip the rest. MoE models move expert layers (n_cpu_moe, which the
 * backend clamps and offsets past dense layers); dense ones step GPU layers.
 */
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

export interface TuneVerdict {
  /** The row auto-tune hands to chat. */
  pick: AggRow;
  /** The raw fastest row, when the pick gave it up for a simpler setting inside the noise. */
  fastest: AggRow | null;
  off: AggRow | null;
  /** Percent over speculation off, or null without an off row. */
  gain: number | null;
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

/** The fastest row, or the simplest one tied with it (fewer drafters, then lower depth). */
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

export function tuneVerdict(
  rows: AggRow[],
  variants: Variant[],
): TuneVerdict | null {
  const chosen = simplestTied(rows, variants);
  if (!chosen) return null;
  const { pick, fastest } = chosen;
  const byLabel = new Map(variants.map((v) => [v.label, v]));
  const off =
    rows.find((r) => familyOf(byLabel.get(r.label)?.load ?? {}) === "off") ??
    null;
  return {
    pick,
    fastest,
    off,
    gain:
      off && off.mean > 0 ? ((pick.mean - off.mean) / off.mean) * 100 : null,
  };
}

/**
 * The context sweep's top for the loaded model. Never below what the server runs now: after an
 * explicit small-context load (an offload row), max_context_length reports that load's window.
 */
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

/** Powers of two from 4K up to the model's window, capped at five rows. */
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

/** Which row is the natural baseline for a preset, when it has one. */
export function defaultBaseline(variants: Variant[]): string | null {
  const auto = variants.find((v) => v.load.gpu_memory_mode === "auto");
  if (auto) return auto.label;
  const off = variants.find((v) => familyOf(v.load) === "off");
  return off?.label ?? variants[0]?.label ?? null;
}

// --- load planning ------------------------------------------------------------

/** The slice of a load request the planner touches; the rest passes through untouched. */
export interface LoadPayload extends VariantLoad {
  model_path: string;
  force_reload?: boolean;
}

/** The slice of /api/inference/status a served-config check reads. */
export interface ServedStatus {
  speculative_type?: string | null;
  spec_fallback_reason?: string | null;
  cache_type_kv?: string | null;
  /** The KV dtype llama-server runs, env and extras included; set even when Studio passed no flag. */
  cache_type_kv_served?: string | null;
  /** Slots the server actually serves after load_model's clamps. */
  parallel_slots?: number | null;
  /** A virtualised Mac GPU: every load is rewritten to run on the CPU. */
  gpu_placement_paravirtual?: boolean | null;
  /** The context window the server runs, after any fit clamp. */
  context_length?: number | null;
  /** Layers llama.cpp reports it put on a GPU, when it reported a count. */
  offloaded_layers?: number | null;
  /** A GPU was detected but llama.cpp's GPU backend did not start. */
  gpu_backend_unavailable?: boolean | null;
  /** Expert layers kept on the CPU; 0 when the model has none to move. */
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


// Flags a row owns through a load field. The backend appends extras after its managed flags, so
// chat's pass-through copies would last-wins over the row; each group is dropped when the row sets
// that field. Arity matches llama_server_args (value flags take the next token unless `=`-joined).
const OFFLOAD_VALUE_FLAGS = ["-ngl", "--gpu-layers", "--n-gpu-layers", "-ncmoe", "--n-cpu-moe", "-fit", "--fit"];
const OFFLOAD_BOOL_FLAGS = ["-cmoe", "--cpu-moe"];
const SPEC_DEPTH_FLAGS = ["--draft-max", "--draft-min", "--spec-draft-n-max", "--spec-draft-n-min"];
// The loader treats --spec-type / --spec-default as owning the mode and skips the row's own.
const SPEC_MODE_VALUE_FLAGS = ["--spec-type"];
const SPEC_MODE_BOOL_FLAGS = ["--spec-default"];
// A draft model left in place makes llama.cpp infer a spec type from its GGUF when none is sent.
const DRAFT_SOURCE_FLAGS = ["--spec-draft-model", "-md", "--model-draft", "--spec-draft-hf", "-hfd", "-hfrd", "--hf-repo-draft"];
const NO_MODEL_DRAFTER: ReadonlySet<Family> = new Set(["off", "ngram"]);
const CONTEXT_FLAGS = ["-c", "--ctx-size"];
const PARALLEL_FLAGS = ["-np", "--parallel"];
const KV_CACHE_FLAGS = ["-ctk", "--cache-type-k", "-ctv", "--cache-type-v"];
const DRAFT_CACHE_FLAGS = [
  "-ctkd",
  "--cache-type-k-draft",
  "--spec-draft-type-k",
  "-ctvd",
  "--cache-type-v-draft",
  "--spec-draft-type-v",
];

function stripFlags(
  args: readonly string[],
  valueFlags: readonly string[],
  boolFlags: readonly string[] = [],
): string[] {
  const out: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const eq = args[i].indexOf("=");
    const name = eq >= 0 ? args[i].slice(0, eq) : args[i];
    if (valueFlags.includes(name)) {
      if (eq < 0) i++;
      continue;
    }
    if (boolFlags.includes(name)) continue;
    out.push(args[i]);
  }
  return out;
}

/** The user's own extra args, minus any ngram tuning an earlier variant left behind. */
export function userExtraArgs(args: readonly string[] | null | undefined): string[] {
  return stripFlags(args ?? [], NGRAM_FLAGS);
}

export function variantLoad<T extends LoadPayload>(
  base: T,
  variant: Variant,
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
        ...(NO_MODEL_DRAFTER.has(familyOf(load)) ? DRAFT_SOURCE_FLAGS : []),
      ],
      SPEC_MODE_BOOL_FLAGS,
    );
  if (load.max_seq_length !== undefined) baseArgs = stripFlags(baseArgs, CONTEXT_FLAGS);
  if (load.n_parallel !== undefined) baseArgs = stripFlags(baseArgs, PARALLEL_FLAGS);
  if (load.cache_type_kv !== undefined) baseArgs = stripFlags(baseArgs, KV_CACHE_FLAGS);
  if (load.spec_draft_cache_type !== undefined) baseArgs = stripFlags(baseArgs, DRAFT_CACHE_FLAGS);
  return {
    ...base,
    ...rest,
    // Always explicit: omitted, the backend re-applies the model's stored args, which after
    // an ngram row would carry that row's tuning into the next one.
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
  // Every manual placement collapses to gpu_layers=0 there, so the rows would chart one CPU
  // config under many GPU labels.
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
    const got = canonicalSpec(st.speculative_type);
    if (got !== canonicalSpec(want))
      return `The server ran ${got} instead of ${canonicalSpec(want)}`;
  }
  const ranKv = servedKv(st as Record<string, unknown>);
  if (variant.load.cache_type_kv && ranKv && ranKv !== variant.load.cache_type_kv) {
    return `The server ran KV ${ranKv} instead of ${variant.load.cache_type_kv}`;
  }
  if (variant.load.spec_draft_cache_type && st.draft_cache_type === false)
    return "this llama.cpp build has no draft KV cache flags, so the drafter kept its default cache";
  // A build without --kv-unified clamps multi-slot loads back to one, so a 2- or 4-slot row
  // would measure the same one-slot server; skip it instead of charting it as its own config.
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

/** The KV dtype a load ran: the served pair when the backend reports it, else what Studio passed. */
function servedKv(st: Record<string, unknown>): string | null {
  const ran = st.cache_type_kv_served ?? st.cache_type_kv;
  return typeof ran === "string" && ran ? ran : null;
}

const DRAFTED: ReadonlySet<string> = new Set(["mtp", "mtp+ngram", "dspark", "dflash"]);

// Sweeps whose rows set speculation themselves; the others hold it where the first row ran.
const SPEC_SWEEPS: ReadonlySet<SweepKind> = new Set(["spec", "draft", "ngram", "dspark", "tune"]);

/**
 * What later rows inherit from the first loaded row, so a sweep changes only its own field. Without
 * it chat's Auto context is refitted per row, which moves expert spill and Auto's MTP choice too.
 */
export function pinFromServed(
  sweep: SweepKind,
  base: VariantLoad,
  served: Record<string, unknown>,
): VariantLoad {
  const pin: VariantLoad = {};
  const ctx = served.context_length;
  const ownContext = sweep === "context" || sweep === "offload";
  if (!ownContext && !(base.max_seq_length && base.max_seq_length > 0) && typeof ctx === "number" && ctx > 0)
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
  // Auto resolves per load; pin what it ran. "default" (--spec-default) has no row to name it.
  // Auto's fallbacks on a build without ngram-mod emit no --spec-type, so nothing is served: off.
  const ran =
    served.speculative_type_served == null && typeof served.spec_fallback_reason === "string" && served.spec_fallback_reason
      ? "none"
      : served.speculative_type_served;
  if (
    !SPEC_SWEEPS.has(sweep) &&
    canonicalSpec(served.speculative_type as string | null) === "auto" &&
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

/** The context, slot count and KV chat itself served before the sweep, held from the first row on: they are
 *  what chat runs and what the sweep restores, not what Auto happens to pick for row 1. */
export function heldFromChat(
  sweep: SweepKind,
  base: VariantLoad,
  chatServed: Record<string, unknown>,
): VariantLoad {
  const p = pinFromServed(sweep, base, chatServed);
  return {
    // With context and slots fixed, Auto can't refit row 1 bigger and squeeze the drafter out.
    ...(p.max_seq_length !== undefined ? { max_seq_length: p.max_seq_length } : {}),
    ...(p.n_parallel !== undefined ? { n_parallel: p.n_parallel } : {}),
    ...(p.cache_type_kv !== undefined ? { cache_type_kv: p.cache_type_kv } : {}),
  };
}

/** A load or generation that failed for memory, so the runner can skip the hungrier rows after it. */
export function looksOutOfMemory(message: string): boolean {
  // The last two are Studio's own refusals before llama-server starts (GpuMemoryShortError).
  return /out of memory|OOM|failed to allocate|couldn't allocate memory|cudaMalloc|hipMalloc|ErrorOutOfDeviceMemory|not enough (video )?memory|needs? about [\d.]+ Gi?B|only [\d.]+ Gi?B (is free|remains)/i.test(
    message,
  );
}

/**
 * How a generation failure counts: over its time limit it ran slow (an offload row can, by
 * design), which must not skip the GPU-heavier rows; only a memory error does.
 */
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

// --- prompts -----------------------------------------------------------------

export interface PromptSet {
  id: string;
  name: string;
  hint: string;
  prompts: string[];
}

// Several prompts per set so measured runs can rotate: llama.cpp's ngram cache learns a
// repeated answer, and one prompt sent N times measures copying, not drafting.
// --- chat session -----------------------------------------------------------------
// Each turn is the request chat would send with what chat has on (system and project prompt, tools,
// MCP, reasoning), replaying the whole history the way chat does. See api/chat-session.ts.

/** A session turn's request body from chat's builders. Drops what ties it to a chat (thread id, Max
 *  Tokens) and the history's own `rolling` flag, which rides in the extras, not the body. */
export function sessionRequestBody(parts: {
  replay: { rolling?: boolean } & Record<string, unknown>;
  extras: Record<string, unknown>;
  reasoning: Record<string, unknown>;
  permissionMode: string;
  seed: number | null | undefined;
}): Record<string, unknown> {
  const { rolling: _rolling, ...replay } = parts.replay;
  const { thread_id: _thread, max_tokens: _max, ...tools } = parts.extras;
  const mode = parts.permissionMode;
  return {
    ...replay,
    ...tools,
    ...parts.reasoning,
    // Chat's own rule: "ask" sends true, "full" false, "auto" and "off" omit it.
    ...(mode === "auto" || mode === "off" ? {} : { confirm_tool_calls: mode === "ask" }),
    ...(typeof parts.seed === "number" ? { seed: parts.seed } : {}),
  };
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



export function promptsFor(setId: string, custom: string): string[] {
  if (setId === CUSTOM_PROMPT_ID) {
    const lines = custom
      .split(/\n\s*---+\s*\n/)
      .map((p) => p.trim())
      .filter(Boolean);
    return lines.length ? lines : [];
  }
  return (
    PROMPT_SETS.find((s) => s.id === setId)?.prompts ?? PROMPT_SETS[0].prompts
  );
}

// --- results -------------------------------------------------------------------

export interface RunResult {
  variant: string;
  /** 0-based, warm-ups included. */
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
  /** Set on the first run after a load. */
  loadMs: number | null;
  at: number;
  /** Requests in flight together in this run (a parallel row's slot count), and which one this is. */
  streams?: number | null;
  stream?: number | null;
  /** A chat session's turn, from 0; null for a single prompt. */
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
  /** Why a row was skipped or failed, in the user's words where we can. */
  reason?: string;
  /** What the server actually ran after the load. */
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
  /** A system message went out (chat's prompt, a project's instructions or AGENTS.md). */
  systemPrompt: boolean;
  permissionMode: string | null;
  /** Chat's fixed seed, which turns llama-server's prompt cache off; null when chat draws one per request. */
  seed?: number | null;
}

export interface BenchConfig {
  sweep: SweepKind;
  /** The model to benchmark when it is not the one chat has loaded (any kind of run). */
  tuneModel?: string | null;
  /** Its GGUF quant, from the model picker. */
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
  /** The load field it feeds, so a sweep that varies it can say so. */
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
  /** Percent over the baseline mean; null for the baseline itself or without one. */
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

/**
 * One row per variant with a measured (non-warm-up) run, fastest first and the baseline
 * last. Throughput is the server's own rate; the client rate stands in only when a run
 * came back without timings, and the row says so.
 */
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
  // With streams in flight together, a row's number is what the server got through: every
  // stream's tokens over the run's wall time. Every row of that run is counted the same way.
  const concurrent = results.some((r) => !r.warmup && (r.streams ?? 1) > 1);
  const rows: AggRow[] = [];
  for (const [label, list] of byLabel) {
    list.sort((a, b) => a.rep - b.rep);
    const server = list.map((r) => r.tps).filter(finite);
    // Fall back to the client rate per completion, not per row, so one run that came back
    // without server timings doesn't drop out of the mean, range and sample count.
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
      // A stream's session turns run one after another, so its wall is their sum; the rep lasts
      // as long as its slowest stream.
      // A stream with no token count makes its rep's total unknown, so that rep is left out.
      let totalTokens = 0;
      let totalMs = 0;
      for (const rep of new Set(list.map((r) => r.rep))) {
        const inRep = list.filter((r) => r.rep === rep);
        if (inRep.some((r) => r.genTokens === null)) continue;
        const walls = new Map<number, number>();
        for (const r of inRep) {
          totalTokens += r.genTokens ?? 0;
          walls.set(r.stream ?? 0, (walls.get(r.stream ?? 0) ?? 0) + r.wallMs);
        }
        totalMs += Math.max(0, ...walls.values());
      }
      throughput = totalMs > 0 ? (totalTokens / totalMs) * 1000 : null;
      // One stream's decode rate is not a concurrent row's throughput: no countable rep, no row.
      if (throughput === null) continue;
    }
    // Range, sample count and first run are per rep, in the row's own unit: a rep's turns and
    // streams are one sample, never a turn or one stream set against a whole rep.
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

/** The one sentence under the chart title. */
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
  /** The raw fastest row, when `best` is a simpler setting tied with it. */
  fastest: AggRow | null;
  baseline: AggRow | null;
  speedup: number | null;
  bestAccept: AggRow | null;
}

export function highlights(rows: AggRow[], variants: Variant[] = []): Highlights {
  const baseline = rows.find((r) => r.isBaseline) ?? null;
  const others = rows.filter((r) => !r.isBaseline);
  // The fastest row overall, which can be the baseline (an offload sweep's Auto fit), or the
  // simplest row tied with it.
  const chosen = simplestTied(rows, variants);
  // The best challenger against the baseline, below 1 when nothing beat it.
  const speedup =
    others[0] && baseline && baseline.mean > 0
      ? others[0].mean / baseline.mean
      : null;
  const withAccept = others.filter((r) => r.acceptRate !== null);
  const bestAccept = withAccept.length
    ? withAccept.reduce((a, b) =>
        (b.acceptRate ?? 0) > (a.acceptRate ?? 0) ? b : a,
      )
    : null;
  return {
    best: chosen?.pick ?? null,
    fastest: chosen?.fastest ?? null,
    baseline,
    speedup,
    bestAccept,
  };
}

/**
 * Rows whose measured runs climb steadily, the ngram-cache signature: the steady state
 * is more than 1.5× the first measured run.
 */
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

/** Whether a measured rate means the row spilled out of VRAM; `fastest` 0 skips the relative floor. */
export function spilled(rate: number, warmup: boolean, fastest: number): boolean {
  if (!(rate > 0)) return false;
  return rate < FLOOR_TPS || (!warmup && fastest > 0 && rate < fastest * FLOOR_FRACTION);
}

/** One rep's rate, counted as the row is: every stream's tokens over the slowest stream's wall
 *  (its turns summed) when the run is concurrent, else tokens over decode time. */
export function repRate(list: RunResult[], concurrent: boolean): number | null {
  if (concurrent) {
    if (list.some((r) => r.genTokens === null)) return null;
    let tokens = 0;
    const walls = new Map<number, number>();
    for (const r of list) {
      tokens += r.genTokens ?? 0;
      walls.set(r.stream ?? 0, (walls.get(r.stream ?? 0) ?? 0) + r.wallMs);
    }
    const wall = Math.max(0, ...walls.values());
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

/** Every run of every variant in order, for the run-by-run chart. */
export function runSeries(
  results: RunResult[],
  variants: Variant[],
): RunSeries[] {
  const out: RunSeries[] = [];
  const concurrent = results.some((r) => !r.warmup && (r.streams ?? 1) > 1);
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

/** Throughput against draft depth, one line per family. Rows with no depth are left out. */
export function depthSeries(
  rows: AggRow[],
  variants: Variant[],
): DepthSeries[] {
  const byFamily = new Map<Family, DepthPoint[]>();
  for (const r of rows) {
    const load = variants.find((v) => v.label === r.label)?.load;
    const n = load?.spec_draft_n_max;
    if (r.family === "off" || typeof n !== "number") continue;
    // Tuned ngram and draft-cache variants share a depth with the plain row; the depth line
    // keeps plain rows only, so it doesn't stack several measurements at one x.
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

// --- formatting ----------------------------------------------------------------

export function fmtRate(x: number): string {
  return `${x >= 100 ? x.toFixed(0) : x.toFixed(1)} tok/s`;
}

export function fmtPct(p: number | null): string {
  if (p === null) return "";
  return `${p > 0 ? "+" : ""}${Math.round(p)}%`;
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

/** The load fields a sweep changes from row to row. */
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

/** The context rows ran at: a sweep's pinned value, "varied", or what chat had loaded. */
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
  const outside = m.outsideRequests ?? 0;
  return [
    what.join(" · "),
    baseLine(run.base, run.config.variants),
    machine.join(" · "),
    build.join(" · "),
    outside > 0
      ? `${outside} other request${outside === 1 ? "" : "s"} reached the server during this run, so some rows may read slow`
      : "",
  ].filter(Boolean);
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

/**
 * What a combined row's draft counts can and can't say. llama-server reports one draft_n and
 * draft_n_accepted per request for every drafter together, so the split is never shown.
 */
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
  return `ngram drafted nothing in this sweep. It only helps when the output repeats text already in the context (code edits, quoting, structured output). ${hint}`;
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

export interface TurnStat {
  turn: number;
  /** Measured runs of this turn that called a tool; their TTFT is left out. */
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
  // Concurrent rows report what the server got through and, beside it, one stream's own rate.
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
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

// Per row, from what the server reported after that row's load.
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
