// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  type AggRow,
  type BenchRun,
  type LoadPayload,
  type RunResult,
  type SweepKind,
  type Variant,
  type VariantOutcome,
  aggregate,
  SESSION_THREADS,
  SESSION_TURNS,
  SWEEP_TITLE,
  acceptText,
  chatFeaturesShort,
  chatFeaturesText,
  drafterNote,
  runProgress,
  stepText,
  timeLeft,
  ngramIdleNote,
  tied,
  vsBaselineText,
  completionTokens,
  spilled,
  tooSlowReason,
  repRate,
  generationStop,
  lanePromptIndex,
  heldFromChat,
  heldMismatch,
  runDetails,
  runSeries,
  sessionTurns,
  baseLine,
  canonicalSpec,
  contextSteps,
  depthSeries,
  familyOf,
  footerLines,
  groupReasons,
  headline,
  highlights,
  looksOutOfMemory,
  looksOutOfVram,
  ngramArgs,
  offloadDemand,
  offloadVariants,
  pinFromServed,
  promptsFor,
  rampingRows,
  residentContextTop,
  servedMismatch,
  switchVariant,
  servedNote,
  sharedContext,
  sweepVariants,
  osShort,
  toMarkdown,
  toCsv,
  simplestTied,
  variantLoad,
  withPin,
} from "../src/features/benchmarks/lib/bench-math.ts";

function result(variant: string, rep: number, tps: number | null, extra: Partial<RunResult> = {}): RunResult {
  return {
    variant,
    rep,
    warmup: false,
    promptIndex: 0,
    tps,
    promptTps: null,
    promptTokens: 40,
    genTokens: 256,
    ttftMs: 120,
    wallMs: 5000,
    clientTps: null,
    draftN: null,
    draftAccepted: null,
    loadMs: null,
    at: rep,
    ...extra,
  };
}

const OFF: Variant = { label: "Speculation off", load: { speculative_type: "off", spec_draft_n_max: null } };
const MTP3: Variant = { label: "MTP · 3 draft tokens", load: { speculative_type: "mtp", spec_draft_n_max: 3 } };
const MTP4: Variant = { label: "MTP · 4 draft tokens", load: { speculative_type: "mtp", spec_draft_n_max: 4 } };

test("aggregate orders every row fastest first, baseline included, and measures against the baseline", () => {
  const rows = aggregate(
    [
      result(OFF.label, 0, 29),
      result(OFF.label, 1, 30),
      result(MTP3.label, 0, 55, { draftN: 100, draftAccepted: 78 }),
      result(MTP3.label, 1, 57, { draftN: 100, draftAccepted: 78 }),
      result(MTP4.label, 0, 33),
    ],
    [OFF, MTP3, MTP4],
    OFF.label,
  );
  assert.deepEqual(
    rows.map((r) => r.label),
    [MTP3.label, MTP4.label, OFF.label],
  );
  assert.equal(rows[0].mean.toFixed(3), (512 / (256 / 55 + 256 / 57)).toFixed(3));
  assert.equal(Math.round(rows[0].pct ?? 0), 90);
  assert.equal(rows[0].acceptRate, 0.78);
  assert.equal(rows[2].isBaseline, true);
  assert.equal(rows[2].pct, null);
});

test("a baseline that isn't the slowest sits where its speed puts it", () => {
  const F16: Variant = { label: "KV cache f16", load: { cache_type_kv: "f16" } };
  const Q8: Variant = { label: "KV cache q8_0", load: { cache_type_kv: "q8_0" } };
  const Q4: Variant = { label: "KV cache q4_0", load: { cache_type_kv: "q4_0" } };
  const rows = aggregate(
    [result(F16.label, 0, 109), result(Q8.label, 0, 111), result(Q4.label, 0, 100)],
    [F16, Q8, Q4],
    F16.label,
  );
  assert.deepEqual(
    rows.map((r) => r.label),
    [Q8.label, F16.label, Q4.label],
  );
});

test("warm-ups are left out of the mean but a missing server rate falls back to the client one", () => {
  const rows = aggregate(
    [result(MTP3.label, 0, 10, { warmup: true }), result(MTP3.label, 1, 50), result(OFF.label, 0, null, { clientTps: 25 })],
    [OFF, MTP3],
    null,
  );
  const mtp = rows.find((r) => r.label === MTP3.label);
  const off = rows.find((r) => r.label === OFF.label);
  assert.equal(mtp?.mean, 50);
  assert.equal(mtp?.n, 1);
  assert.equal(off?.mean, 25);
  assert.equal(off?.clientOnly, true);
});

test("a row that ramps across runs is flagged as a cache effect", () => {
  const ngram: Variant = { label: "Ngram", load: { speculative_type: "ngram" } };
  const rows = aggregate(
    [41, 96, 117, 123].map((tps, i) => result(ngram.label, i, tps)).concat([55, 56, 57].map((tps, i) => result(MTP3.label, i, tps))),
    [ngram, MTP3],
    null,
  );
  assert.deepEqual(
    rampingRows(rows).map((r) => r.label),
    ["Ngram"],
  );
});

test("headline names the winner as a multiple of the baseline", () => {
  const rows = aggregate([result(OFF.label, 0, 29.25), result(MTP3.label, 0, 56)], [OFF, MTP3], OFF.label);
  assert.equal(headline(rows), "MTP · 3 draft tokens runs 1.9× speculation off. 1 of 1 settings beat it.");
});

test("families follow the mode, including legacy spellings", () => {
  assert.equal(familyOf({ speculative_type: "draft-mtp" }), "mtp");
  assert.equal(familyOf({ speculative_type: "ngram-mod" }), "ngram");
  assert.equal(familyOf({ speculative_type: "none" }), "off");
  assert.equal(familyOf({ cache_type_kv: "q8_0" }), "other");
  assert.equal(canonicalSpec("draft-mtp,ngram-mod"), "mtp+ngram");
  assert.equal(canonicalSpec(""), "auto");
  assert.equal(canonicalSpec("default"), "auto");
});

test("every preset has unique labels, since a label is a row's identity", () => {
  for (const kind of ["spec", "draft", "ngram", "dspark", "kv", "context", "parallel", "tune"] as const) {
    const labels = sweepVariants(kind, 131072).map((v) => v.label);
    assert.equal(new Set(labels).size, labels.length, kind);
  }
});

test("one MTP draft token reads the same in the depth sweep and in Auto-tune", () => {
  const depth = sweepVariants("draft").find((v) => v.load.spec_draft_n_max === 1);
  const tune = sweepVariants("tune").find((v) => v.load.speculative_type === "mtp" && v.load.spec_draft_n_max === 1);
  assert.equal(depth?.label, "MTP · 1 draft token");
  assert.equal(tune?.label, depth?.label);
});

test("context steps stop at the model's window and keep at most five rows", () => {
  assert.deepEqual(contextSteps(32768), [4096, 8192, 16384, 32768]);
  assert.deepEqual(contextSteps(40000), [4096, 8192, 16384, 32768, 40000]);
  assert.deepEqual(contextSteps(262144), [16384, 32768, 65536, 131072, 262144]);
  assert.deepEqual(contextSteps(2048), [2048]);
});

test("a row replaces chat's ngram tuning only when it brings its own", () => {
  const chat = ["--threads", "8", ...ngramArgs({ match: 12, min: 8 })];
  const base: LoadPayload = { model_path: "unsloth/m", llama_extra_args: chat };
  const tuned = variantLoad(base, {
    label: "Ngram · match 16, min 8",
    load: { speculative_type: "ngram", llama_extra_args: ngramArgs({ match: 16, min: 8 }) },
  });
  assert.deepEqual(tuned.llama_extra_args, ["--threads", "8", ...ngramArgs({ match: 16, min: 8 })]);
  assert.equal(tuned.force_reload, true);
  const plain = variantLoad(base, MTP3);
  assert.deepEqual(plain.llama_extra_args, chat);
  assert.equal(plain.speculative_type, "mtp");
  const kv = variantLoad(base, { label: "KV cache q4_0", load: { cache_type_kv: "q4_0" } });
  assert.deepEqual(kv.llama_extra_args, chat);
});

test("a fallen-back or silently kept load is caught before it is measured", () => {
  assert.equal(servedMismatch(MTP3, { speculative_type: "mtp" }), null);
  assert.equal(servedMismatch(MTP3, { speculative_type: "default", spec_fallback_reason: "binary_no_mtp" }), "this llama.cpp build has no MTP support");
  assert.equal(servedMismatch(MTP3, { speculative_type: "ngram" }), "The server ran ngram instead of mtp");
  const both: Variant = { label: "MTP + ngram", load: { speculative_type: "mtp+ngram", spec_draft_n_max: 3 } };
  const asked = { speculative_type: "mtp+ngram" };
  assert.equal(servedMismatch(both, { ...asked, speculative_type_served: "ngram-mod,draft-mtp" }), null);
  assert.equal(servedMismatch(both, { ...asked, speculative_type_served: "draft-mtp" }), "The server ran mtp instead of mtp+ngram");
  const dflash: Variant = { label: "DFlash", load: { speculative_type: "dflash" } };
  const chained = { speculative_type_served: "ngram-mod,draft-dflash", spec_draft_n_max_served: 6 };
  assert.equal(servedMismatch(dflash, { speculative_type: "dflash", ...chained }), null);
  assert.equal(pinFromServed("kv", { max_seq_length: 8192 }, { speculative_type: "auto", ...chained }).speculative_type, "dflash");
  const off: Variant = { label: "Speculation off", load: { speculative_type: "off" } };
  assert.equal(servedMismatch(off, { speculative_type: "off", speculative_type_served: "none" }), null);
  // A KV row never picked a mode, so an old fallback on the base load is not its problem.
  const kv: Variant = { label: "KV cache q4_0", load: { cache_type_kv: "q4_0" } };
  assert.equal(servedMismatch(kv, { spec_fallback_reason: "binary_no_mtp", cache_type_kv: "q4_0" }), null);
  assert.equal(servedMismatch(kv, { cache_type_kv: "f16" }), "The server ran KV f16 instead of q4_0");
});

test("custom prompts split on --- lines", () => {
  assert.deepEqual(promptsFor("custom", "one\n---\ntwo\n  ---  \nthree"), ["one", "two", "three"]);
  assert.deepEqual(promptsFor("custom", "   "), []);
  assert.equal(promptsFor("code", "").length, 5);
});

test("depth lines leave out tuned ngram rows and families with a single point", () => {
  const tuned: Variant = { label: "MTP + ngram · match 8, min 8", load: { speculative_type: "mtp+ngram", spec_draft_n_max: 3, llama_extra_args: ["--spec-ngram-mod-n-match", "8"] } };
  const rows = aggregate(
    [result(MTP3.label, 0, 56), result(MTP4.label, 0, 33), result(tuned.label, 0, 130)],
    [MTP3, MTP4, tuned],
    null,
  );
  const depth = depthSeries(rows, [MTP3, MTP4, tuned]);
  assert.deepEqual(
    depth.map((s) => [s.family, s.points.map((p) => p.n)]),
    [["mtp", [3, 4]]],
  );
});

test("the markdown export carries provenance and the rows that did not run", () => {
  const run: BenchRun = {
    id: "r",
    createdAt: Date.UTC(2026, 8, 10),
    finishedAt: null,
    model: "unsloth/Qwen3.8-27B-GGUF",
    ggufVariant: "Q4_K_M",
    kv: "q8_0",
    context: 32768,
    config: {
      sweep: "draft",
      variants: [OFF, MTP3],
      baseline: OFF.label,
      promptSet: "chat",
      customPrompt: "",
      rotatePrompts: true,
      maxTokens: 256,
      warmup: 1,
      repetitions: 3,
      temperature: 0.7,
      seed: 3407,
      restoreAfter: true,
    },
    meta: { gpu: "AMD Radeon AI PRO R9700", vramGb: 31.86, backend: "vulkan", llamaTag: "b10840" },
    outcomes: [
      { label: OFF.label, state: "done" },
      { label: "DFlash · 3 draft tokens", state: "skipped", reason: "this model ships no drafter for this mode" },
    ],
    results: [result(OFF.label, 0, 29), result(MTP3.label, 0, 56)],
  };
  assert.deepEqual(footerLines(run), [
    "Qwen3.8-27B Q4_K_M · KV q8_0 · ctx 32K · 3 measured runs per setting (+1 warm-up) · 256 max tokens · prompts rotated",
    "AMD Radeon AI PRO R9700 32 GB · Vulkan",
    "llama.cpp b10840 · 2026-09-10",
  ]);
  assert.equal(
    footerLines({ ...run, meta: { ...run.meta, outsideRequests: 2 } }).at(-1),
    "2 other requests reached the server during this run, so some rows may read slow",
  );
  // Details says the same, one fact a row; what a run didn't record is left out.
  const details = Object.fromEntries(runDetails(run).map((d) => [d.label, d.value]));
  delete details.Ran;
  assert.deepEqual(details, {
    Model: "Qwen3.8-27B Q4_K_M",
    Context: "32K",
    "KV cache": "q8_0",
    Prompt: "Everyday chat",
    "Each row": "3 runs + 1 warm-up",
    "Max tokens": "256",
    GPU: "AMD Radeon AI PRO R9700 32 GB",
    Backend: "Vulkan",
    "llama.cpp": "b10840",
  });
  const md = toMarkdown(run, aggregate(run.results, run.config.variants, OFF.label));
  assert.match(md, /\| MTP · 3 draft tokens \| 56\.0 tok\/s \| \+93% \|/);
  assert.match(md, /- DFlash · 3 draft tokens: skipped, this model ships no drafter for this mode/);
});

test("chat's settings print in the footer, with the swept one marked varied", () => {
  const base = [
    { field: "cache_type_kv", label: "KV Cache Dtype", value: "q8_0" },
    { field: "speculative_type", label: "Speculative Decoding", value: "MTP+Ngram" },
    { field: "spec_draft_n_max", label: "Draft Tokens", value: "3" },
    { field: "n_parallel", label: "Parallel Slots", value: "2" },
  ];
  assert.equal(baseLine(base, [OFF, MTP3]), "KV Cache Dtype q8_0 · Speculative Decoding varied · Draft Tokens varied · Parallel Slots 2");
  const kv: Variant = { label: "KV cache f16", load: { cache_type_kv: "f16" } };
  assert.equal(baseLine(base, [kv]), "KV Cache Dtype varied · Speculative Decoding MTP+Ngram · Draft Tokens 3 · Parallel Slots 2");
});

test("auto-tune covers off, MTP depths, ngram and the pair, and prefers the simpler row inside the margin", () => {
  const variants = sweepVariants("tune");
  assert.deepEqual(
    variants.map((v) => v.load.speculative_type),
    ["off", "mtp", "mtp", "mtp", "mtp", "ngram", "mtp+ngram", "mtp+ngram"],
  );
  const results: RunResult[] = [];
  const rates: Record<string, number> = {
    "Speculation off": 30,
    "MTP · 1 draft token": 38,
    "MTP · 2 draft tokens": 41.5,
    "MTP · 3 draft tokens": 42, // fastest, but within 3% of the 2-token row
    "MTP · 4 draft tokens": 39,
    "Ngram · match 24, min 48 (stock)": 31,
    "MTP + ngram · 2 draft tokens": 42.5, // fastest of all, one more knob than MTP alone
    "MTP + ngram · 3 draft tokens": 40,
  };
  for (const [label, tps] of Object.entries(rates)) results.push(result(label, 0, tps));
  const verdict = simplestTied(aggregate(results, variants, null), variants);
  assert.ok(verdict);
  assert.equal(verdict.pick.label, "MTP · 2 draft tokens");
  assert.equal(verdict.fastest?.label, "MTP + ngram · 2 draft tokens");
});

test("os strings read as a person would say them", () => {
  assert.equal(osShort("Windows-11-10.0.26200-SP0"), "Windows 11 (10.0.26200)");
  assert.equal(osShort("macOS-15.3-arm64-arm-64bit"), "macOS 15.3 arm64");
  assert.equal(osShort("Linux-6.8.0-45-generic-x86_64-with-glibc2.39"), "Linux 6.8.0");
  assert.equal(osShort(null), "");
});

test("offload rows scale to the MoE layer count and run from the least VRAM to the most", () => {
  const rows = offloadVariants({ layers: 48, moeLayers: 40 });
  assert.deepEqual(
    rows.map((r) => r.label),
    [
      "Auto fit",
      "Experts on CPU · all 40 layers",
      "Experts on CPU · 30 of 40 layers",
      "Experts on CPU · 20 of 40 layers",
      "Experts on CPU · 10 of 40 layers",
      "All on GPU",
    ],
  );
  assert.equal(rows[0].load.gpu_memory_mode, "auto");
  // Every row pins the same context, so auto and manual compare.
  assert.ok(rows.every((r) => r.load.max_seq_length === 8192));
  const demands = rows.slice(1).map((r) => offloadDemand(r.load) ?? -1);
  assert.deepEqual([...demands].sort((a, b) => a - b), demands);
  assert.equal(offloadDemand(rows[0].load), null);
});

test("a dense model gets GPU layer steps, and an unknown shape still gets sensible rows", () => {
  const dense = offloadVariants({ layers: 40, moeLayers: 0 });
  assert.deepEqual(
    dense.map((r) => r.label),
    [
      "Auto fit",
      "GPU layers · 10 of 40",
      "GPU layers · 20 of 40",
      "GPU layers · 30 of 40",
      "All on GPU",
    ],
  );
  assert.ok(dense.every((r) => (r.load.n_cpu_moe ?? 0) === 0));
  const unknown = offloadVariants(null);
  assert.equal(unknown[1].load.n_cpu_moe, 999);
  assert.equal(new Set(unknown.map((r) => r.label)).size, unknown.length);
});

test("unknown-shape expert rows that collapse onto another placement are skipped", () => {
  const [, all, n32, n24, n16, , allGpu] = offloadVariants(null);
  const served = (want: Variant, moe: number) => ({
    n_moe_layers: moe,
    n_cpu_moe: moe ? Math.min(want.load.n_cpu_moe ?? 0, 999) : 0,
  });
  assert.equal(servedMismatch(all, served(all, 24)), null);
  assert.match(servedMismatch(n32, served(n32, 24)) ?? "", /24 expert layers/);
  assert.match(servedMismatch(n24, served(n24, 24)) ?? "", /24 expert layers/);
  assert.equal(servedMismatch(n16, served(n16, 24)), null);
  // Dense: the backend sends no --n-cpu-moe and reports 0, so only All on GPU is left.
  assert.equal(servedMismatch(all, served(all, 0)), "This model has no expert layers to keep on the CPU");
  assert.equal(servedMismatch(n16, served(n16, 0)), "This model has no expert layers to keep on the CPU");
  assert.equal(servedMismatch(allGpu, served(allGpu, 0)), null);
  // Known shape: the all row asks for exactly the MoE count and still runs.
  const known = offloadVariants({ layers: 48, moeLayers: 40 });
  assert.ok(known.every((r) => servedMismatch(r, { n_moe_layers: 40, n_cpu_moe: r.load.n_cpu_moe ?? 0 }) === null));
});

test("draft-cache rows are skipped on a build that drops the draft KV dtype", () => {
  const q4: Variant = {
    label: "DSpark · draft KV q4_0",
    load: { speculative_type: "dspark", spec_draft_cache_type: "q4_0" },
  };
  const plain: Variant = { label: "DSpark · 3", load: { speculative_type: "dspark", spec_draft_n_max: 3 } };
  const served = { speculative_type: "dspark" };
  assert.equal(
    servedMismatch(q4, { ...served, draft_cache_type: false }),
    "this llama.cpp build has no draft KV cache flags, so the drafter kept its default cache",
  );
  assert.equal(servedMismatch(q4, { ...served, draft_cache_type: true }), null);
  assert.equal(servedMismatch(q4, { ...served, draft_cache_type: null }), null);
  assert.equal(servedMismatch(plain, { ...served, draft_cache_type: false }), null);
});

test("a row is skipped when the server ran another draft depth or draft KV dtype", () => {
  const row: Variant = {
    label: "DSpark · 3 · draft KV q4_0",
    load: { speculative_type: "dspark", spec_draft_n_max: 3, spec_draft_cache_type: "q4_0" },
  };
  const ran = { speculative_type: "dspark", spec_draft_n_max_served: 3, spec_draft_cache_type_served: "q4_0" };
  assert.equal(servedMismatch(row, ran), null);
  assert.equal(
    servedMismatch(row, { ...ran, spec_draft_cache_type_served: "q4_0/f16" }),
    "The server ran draft KV q4_0/f16 instead of q4_0",
  );
  assert.equal(
    servedMismatch(row, { ...ran, spec_draft_n_max_served: 8 }),
    "The server drafted 8 tokens instead of 3",
  );
});

test("chat's flags are dropped in every spelling the loader accepts", () => {
  const sent = (load: Variant["load"], args: string[]) =>
    variantLoad({ model_path: "m.gguf", llama_extra_args: args }, { label: "row", load }).llama_extra_args;
  assert.deepEqual(
    sent({ speculative_type: "mtp", spec_draft_n_max: 1 }, [
      "--spec_type", "draft-mtp", "--spec_draft_n_max=8", "--draft_max", "8", "--jinja",
    ]),
    ["--jinja"],
  );
});

test("a value every row shares prints as pinned, not varied", () => {
  const line = baseLine(
    [
      { field: "max_seq_length", label: "Context", value: "Auto" },
      { field: "n_cpu_moe", label: "MoE on CPU", value: "0" },
    ],
    offloadVariants({ layers: 48, moeLayers: 40 }),
  );
  assert.match(line, /Context 8192 \(pinned\)/);
  assert.match(line, /MoE on CPU varied/);
});

test("the fastest tile names the baseline when nothing beats it, and the ratio drops below 1", () => {
  const [auto, gpu12] = offloadVariants({ layers: 48, moeLayers: 0 });
  const rows = aggregate(
    [result(auto.label, 0, 112), result(gpu12.label, 0, 4.7)],
    [auto, gpu12],
    auto.label,
  );
  const hl = highlights(rows, { sweep: "offload", variants: [auto, gpu12] });
  assert.equal(hl.best?.label, "Auto fit");
  assert.ok(hl.speedup !== null && hl.speedup < 0.05);
});

test("KV and draft-cache rows drop chat's inherited cache-type flags", () => {
  const sent = (load: Variant["load"], args: string[]) =>
    variantLoad({ model_path: "m.gguf", llama_extra_args: args }, { label: "row", load }).llama_extra_args;
  assert.deepEqual(sent({ cache_type_kv: "f16" }, ["-ctk", "q8_0", "--cache-type-v=q8_0", "-t", "8"]), ["-t", "8"]);
  assert.deepEqual(
    sent({ spec_draft_cache_type: "q4_0" }, ["-ctkd", "q8_0", "--spec-draft-type-v", "q8_0", "--jinja"]),
    ["--jinja"],
  );
  assert.deepEqual(sent({ n_parallel: 2 }, ["-ctk", "q8_0"]), ["-ctk", "q8_0"]);
});

test("offload rows drop chat's --fit with its value and --cpu-moe alone", () => {
  const row = offloadVariants({ layers: 48, moeLayers: 40 })[1];
  const own = row.load.llama_extra_args ?? [];
  const strip = (args: string[]) => {
    const sent = variantLoad({ model_path: "m.gguf", llama_extra_args: args }, row);
    return (sent.llama_extra_args ?? []).slice(0, -own.length || undefined);
  };
  assert.deepEqual(strip(["--fit", "off", "-t", "8"]), ["-t", "8"]);
  assert.deepEqual(strip(["-fit=on", "--jinja"]), ["--jinja"]);
  assert.deepEqual(strip(["--cpu-moe", "-t", "8"]), ["-t", "8"]);
  assert.deepEqual(strip(["-cmoe", "--jinja"]), ["--jinja"]);
});

test("offload rows are skipped on a virtualised Mac GPU, where every load runs on the CPU", () => {
  const manual: Variant = {
    label: "12 layers on GPU",
    load: { gpu_memory_mode: "manual", gpu_layers: 12, n_cpu_moe: 0 },
  };
  const auto: Variant = { label: "Auto fit", load: { gpu_memory_mode: "auto", gpu_layers: -1 } };
  assert.equal(
    servedMismatch(manual, { gpu_placement_paravirtual: true }),
    "this Mac's GPU is virtualised, so every load runs on the CPU",
  );
  assert.equal(servedMismatch(manual, { gpu_placement_paravirtual: false }), null);
  assert.equal(servedMismatch(auto, { gpu_placement_paravirtual: true }), null);
});

test("offload rows that land on the CPU are skipped, not charted under GPU labels", () => {
  const allGpu: Variant = { label: "All on GPU", load: { gpu_memory_mode: "manual", gpu_layers: 999, n_cpu_moe: 0 } };
  const cpu: Variant = { label: "CPU", load: { gpu_memory_mode: "manual", gpu_layers: 0 } };
  const auto: Variant = { label: "Auto fit", load: { gpu_memory_mode: "auto", gpu_layers: -1 } };
  assert.equal(
    servedMismatch(allGpu, { gpu_backend_unavailable: true, offloaded_layers: 0 }),
    "llama.cpp's GPU backend did not start, so this load ran on the CPU",
  );
  assert.equal(servedMismatch(allGpu, { offloaded_layers: 0 }), "The server placed no layers on the GPU");
  assert.equal(servedMismatch(allGpu, { offloaded_layers: 33 }), null);
  assert.equal(servedMismatch(allGpu, { offloaded_layers: null }), null);
  assert.equal(servedMismatch(cpu, { offloaded_layers: 0 }), null);
  assert.equal(servedMismatch(auto, { gpu_backend_unavailable: true, offloaded_layers: 0 }), null);
});

test("a context row served with a smaller window is skipped, not charted at its label", () => {
  const ctx128k: Variant = { label: "128K", load: { max_seq_length: 131072 } };
  assert.equal(
    servedMismatch(ctx128k, { context_length: 65536 }),
    "The server ran a 65536-token context instead of 131072",
  );
  assert.equal(servedMismatch(ctx128k, { context_length: 131072 }), null);
  assert.equal(servedMismatch(ctx128k, {}), null);
  // 0 asks Studio to pick, so whatever it serves is the row.
  assert.equal(servedMismatch({ label: "auto", load: { max_seq_length: 0 } }, { context_length: 8192 }), null);
});

test("a row's mean is total tokens over total decode time, not the mean of per-run rates", () => {
  // 256 tokens at 20 tok/s (12.8 s) and 16 at 80 tok/s (0.2 s): 272 tokens in 13 s.
  const rows = aggregate(
    [result(MTP3.label, 0, 20), result(MTP3.label, 1, 80, { genTokens: 16 })],
    [MTP3],
    null,
  );
  assert.equal(rows[0].mean.toFixed(3), (272 / 13).toFixed(3));
  assert.equal(rows[0].min, 20);
  assert.equal(rows[0].max, 80);
});

test("rows after the first hold its served context, and what Auto ran on non-spec sweeps", () => {
  const served = {
    context_length: 148992,
    speculative_type: "auto",
    speculative_type_served: "draft-mtp",
    spec_draft_n_max_served: 1,
  };
  assert.deepEqual(pinFromServed("kv", { max_seq_length: 0 }, served), {
    max_seq_length: 148992,
    speculative_type: "mtp",
    spec_draft_n_max: 1,
  });
  // A spec sweep varies speculation itself: only the context is held.
  assert.deepEqual(pinFromServed("spec", { max_seq_length: 0 }, served), { max_seq_length: 148992 });
  assert.deepEqual(pinFromServed("context", {}, served), { speculative_type: "mtp", spec_draft_n_max: 1 });
  // A context chat set itself already holds; Auto that turned drafting off pins to off.
  assert.deepEqual(
    pinFromServed("parallel", { max_seq_length: 8192 }, {
      context_length: 8192,
      speculative_type: "auto",
      speculative_type_served: "none",
      spec_fallback_reason: "mtp_partial_offload",
    }),
    { speculative_type: "off", spec_draft_n_max: null },
  );
  // Auto falling back to ngram-mod (drafter_no_vram, mla_mtp_disabled) keeps ngram, not off.
  assert.deepEqual(
    pinFromServed("kv", { max_seq_length: 8192 }, {
      speculative_type: "auto",
      speculative_type_served: "ngram-mod",
      spec_fallback_reason: "drafter_no_vram",
    }),
    { speculative_type: "ngram", spec_draft_n_max: null },
  );
  // A fallback on a build without ngram-mod emits no --spec-type: nothing served, held as off.
  assert.deepEqual(
    pinFromServed("kv", { max_seq_length: 8192 }, {
      speculative_type: "auto",
      speculative_type_served: null,
      spec_fallback_reason: "drafter_no_vram",
    }),
    { speculative_type: "off", spec_draft_n_max: null },
  );
  // Nothing served without a fallback reason (a pass-through --model-draft) stays unpinned.
  assert.deepEqual(pinFromServed("kv", { max_seq_length: 8192 }, { speculative_type: "auto", speculative_type_served: null }), {});
  // --spec-default has no row to name it, and an explicit chat choice needs no pin.
  assert.deepEqual(pinFromServed("kv", { max_seq_length: 8192 }, { speculative_type: "auto", speculative_type_served: "default" }), {});
  assert.deepEqual(pinFromServed("kv", { max_seq_length: 8192 }, { speculative_type: "mtp", speculative_type_served: "draft-mtp", spec_draft_n_max_served: 3 }), { speculative_type: "mtp", spec_draft_n_max: 3 });
});

test("KV and parallel sweeps hold the other axis where the first row ran", () => {
  const served = { context_length: 207616, parallel_slots: 1, cache_type_kv: "f16" };
  // KV rows keep the first row's slots, parallel rows its KV dtype; each sweep's own field stays free.
  assert.deepEqual(pinFromServed("kv", {}, served), { max_seq_length: 207616, n_parallel: 1 });
  assert.deepEqual(pinFromServed("parallel", {}, served), { max_seq_length: 207616, cache_type_kv: "f16" });
  assert.deepEqual(pinFromServed("spec", {}, served), { max_seq_length: 207616, n_parallel: 1, cache_type_kv: "f16" });
  // Auto-tune varies them itself; a value chat set already holds.
  assert.deepEqual(pinFromServed("tune", {}, served), { max_seq_length: 207616 });
  assert.deepEqual(pinFromServed("spec", { n_parallel: 4, cache_type_kv: "q8_0" }, served), { max_seq_length: 207616 });
  // No KV flag passed: Studio's own field is null, so the served pair names what ran (an env
  // LLAMA_ARG_CACHE_TYPE_K/V included), and it is held by name.
  assert.deepEqual(pinFromServed("parallel", {}, { context_length: 207616, cache_type_kv_served: "f16" }), { max_seq_length: 207616, cache_type_kv: "f16" });
  assert.deepEqual(pinFromServed("parallel", {}, { context_length: 207616, cache_type_kv_served: "q8_0" }), { max_seq_length: 207616, cache_type_kv: "q8_0" });
  // Unknown, asymmetric K/V, or a KV the user's extra args set: nothing is pinned over it.
  assert.deepEqual(pinFromServed("parallel", {}, { context_length: 207616 }), { max_seq_length: 207616 });
  assert.deepEqual(pinFromServed("parallel", {}, { context_length: 207616, cache_type_kv_served: "q8_0/f16" }), { max_seq_length: 207616 });
  assert.deepEqual(pinFromServed("parallel", { llama_extra_args: ["-ctk", "q8_0", "-ctv", "q8_0"] }, { context_length: 207616, cache_type_kv_served: "q8_0" }), { max_seq_length: 207616 });
  // The served pair shows a silent swap even when Studio's own field stays null.
  const held = withPin({ label: "4 parallel slots", load: { n_parallel: 4 } }, { cache_type_kv: "f16" });
  assert.equal(servedMismatch(held, { cache_type_kv: null, cache_type_kv_served: "q8_0", parallel_slots: 4 }), "The server ran KV q8_0 instead of f16");
  // A held f16 the server swapped for q8_0 (4 slots × 207K won't fit) skips the row, visibly.
  const four = withPin({ label: "4 parallel slots", load: { n_parallel: 4 } }, { cache_type_kv: "f16" });
  assert.equal(servedMismatch(four, { cache_type_kv: "q8_0", parallel_slots: 4 }), "The server ran KV q8_0 instead of f16");
  assert.equal(servedMismatch(four, { cache_type_kv: "f16", parallel_slots: 4 }), null);
  // A pinned KV loses to the row's own dtype.
  assert.equal(withPin({ label: "KV cache q4_0", load: { cache_type_kv: "q4_0" } }, { cache_type_kv: "f16" }).load.cache_type_kv, "q4_0");
});

test("a row's own fields win over the pin", () => {
  const Q4: Variant = { label: "KV cache q4_0", load: { cache_type_kv: "q4_0" } };
  const pinned = withPin(Q4, { max_seq_length: 148992, speculative_type: "off", spec_draft_n_max: null });
  assert.equal(pinned.load.max_seq_length, 148992);
  assert.equal(pinned.load.cache_type_kv, "q4_0");
  assert.deepEqual(withPin(MTP3, { speculative_type: "off", spec_draft_n_max: null }).load, MTP3.load);
  assert.equal(withPin(Q4, null), Q4);
});

test("the served note shows Auto's own depth and context", () => {
  assert.equal(
    servedNote({ context_length: 8192, speculative_type: "auto", speculative_type_served: "draft-mtp", spec_draft_n_max_served: 1 }),
    "8K ctx · MTP ×1",
  );
  assert.equal(
    servedNote({ context_length: 148992, speculative_type: "auto", speculative_type_served: "none" }),
    "148,992 ctx · no drafting",
  );
  assert.equal(
    servedNote({ speculative_type_served: "ngram-mod,draft-mtp", spec_draft_n_max_served: 3 }),
    "MTP + ngram ×3",
  );
  // Off launches without --spec-type, so only the request says so.
  assert.equal(servedNote({ context_length: 180224, speculative_type: "off" }), "176K ctx · no drafting");
  assert.equal(servedNote(undefined), "");
});

test("the CSV carries each row's VRAM and what it ran with", () => {
  const outcomes: VariantOutcome[] = [
    {
      label: MTP3.label,
      state: "done",
      served: {
        vram_used_gb: 20.9,
        context_length: 148992,
        speculative_type: "mtp",
        speculative_type_served: "draft-mtp",
        spec_draft_n_max_served: 3,
      },
    },
  ];
  const run = { results: [result(MTP3.label, 1, 35)], outcomes } as unknown as BenchRun;
  const [head, row] = toCsv(run).split("\n");
  const cols = head.split(",");
  const cells = row.split(",");
  assert.equal(cells[cols.indexOf("vramUsedGb")], "20.9");
  assert.equal(cells[cols.indexOf("servedContext")], "148992");
  assert.equal(cells[cols.indexOf("servedSpec")], "draft-mtp");
  assert.equal(cells[cols.indexOf("servedDraftDepth")], "3");
});

test("the context sweep's top never falls below the context the server runs", () => {
  // Seen on an L4 after an offload row: max_context_length 8192 while serving 148,992.
  assert.equal(residentContextTop({ max_context_length: 8192, context_length: 148992 }), 148992);
  assert.equal(residentContextTop({ max_context_length: 202496, context_length: 148992 }), 202496);
  assert.equal(residentContextTop({ native_context_length: 1048576 }), 1048576);
  assert.equal(residentContextTop(null), null);
});

test("Studio's own GPU-memory refusals count as out of memory", () => {
  assert.equal(
    looksOutOfMemory(
      "This model needs about 27.3 GB of GPU memory at a 262144 context, and 21.8 GB is free next to the models already loaded. It fits with a 65536 context.",
    ),
    true,
  );
  assert.equal(
    looksOutOfMemory(
      "This model and its context need about 41.2 GiB, but only 30.5 GiB remains in this Mac's unified-memory budget.",
    ),
    true,
  );
  assert.equal(looksOutOfMemory("Failed to load model: Couldn't allocate memory. Try lowering the context length."), true);
  assert.equal(looksOutOfMemory("ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory"), true);
  assert.equal(looksOutOfMemory("Chat completion answered 400: model not loaded"), false);
});

test("concurrent rows count every stream's tokens over the run's wall time", () => {
  const one = (variant: string, rep: number, tps: number, wallMs: number, extra: Partial<RunResult> = {}) =>
    result(variant, rep, tps, { wallMs, genTokens: 256, ...extra });
  const rows = aggregate(
    [
      // One slot: one stream, 256 tokens in 2 s.
      one("1 parallel slot", 0, 128, 2000, { streams: 1 }),
      // Four slots: four streams of 256 tokens, the slowest done in 3 s, each decoding at 90.
      ...[0, 1, 2, 3].map((k) => one("4 parallel slots", 0, 90, 2900 + k * 25, { streams: 4, stream: k })),
    ],
    [],
    "1 parallel slot",
  );
  const four = rows.find((r) => r.label === "4 parallel slots")!;
  const single = rows.find((r) => r.label === "1 parallel slot")!;
  assert.equal(single.mean.toFixed(3), (256 / 2).toFixed(3));
  assert.equal(four.mean.toFixed(3), ((4 * 256) / 2.975).toFixed(3));
  assert.equal(four.perStream?.toFixed(3), "90.000");
  assert.equal(four.streams, 4);
  const plain = aggregate([one("a", 0, 100, 4000)], [], null);
  assert.equal(plain[0].mean, 100);
  assert.equal(plain[0].perStream, null);
});

test("a chat session reports each turn and keeps tool turns out of first-token time", () => {
  // One distinct conversation per stream of the widest parallel row.
  assert.ok(SESSION_THREADS.length >= 4);
  assert.equal(new Set(SESSION_THREADS.map((t) => t[0])).size, SESSION_THREADS.length);
  assert.ok(SESSION_THREADS.every((t) => t.length >= SESSION_TURNS));
  const turn = (t: number, extra: Partial<RunResult>) => result("Auto", 1, 100, { turn: t, ...extra });
  const stats = sessionTurns([
    turn(0, { ttftMs: 900, promptTps: 1000, promptTokens: 1100, cachedTokens: 0 }),
    turn(1, { ttftMs: 150, promptTps: 400, promptTokens: 40, cachedTokens: 1350 }),
    turn(1, { ttftMs: 9000, promptTps: 400, promptTokens: 40, cachedTokens: 1350, tools: "web_search" }),
    { ...turn(1, { ttftMs: 5000 }), warmup: true },
    result("Auto", 1, 100),
  ]);
  assert.deepEqual(
    stats.map((s) => [s.turn, s.ttftMs, s.promptTokens, s.cachedTokens, s.toolRuns]),
    [
      [0, 900, 1100, 0, 0],
      [1, 150, 40, 1350, 1],
    ],
  );
  // The row's TTFT leaves the tool turn out too.
  const [row] = aggregate(
    [turn(0, { ttftMs: 900 }), turn(1, { ttftMs: 9000, tools: "python" })],
    [],
    null,
  );
  assert.equal(row.ttftMs, 900);
});

test("a concurrent chat session times each stream over all of its turns", () => {
  // Two streams of two 256-token turns: the slowest stream takes 1.0 + 1.5 s.
  const rows = aggregate(
    [0, 1].flatMap((k) =>
      [0, 1].map((t) =>
        result("2 parallel slots", 0, 90, {
          genTokens: 256,
          streams: 2,
          stream: k,
          turn: t,
          wallMs: 1000 + t * 500 - k * 200,
        }),
      ),
    ),
    [],
    null,
  );
  assert.equal(rows[0].mean.toFixed(3), (1024 / 2.5).toFixed(3));
});

test("a chat session's settings read as one line", () => {
  assert.equal(
    chatFeaturesText({
      tools: ["web_search", "python"],
      mcp: true,
      rag: false,
      reasoning: "high",
      systemPrompt: true,
      permissionMode: "auto",
    }),
    "tools web_search, python · MCP on · thinking high · system prompt on · permissions auto",
  );
  assert.equal(
    chatFeaturesText({ tools: [], mcp: false, rag: false, reasoning: null, systemPrompt: false, permissionMode: null }),
    "tools off · no system prompt",
  );
});

test("the run-by-run chart has one point per rep, however many turns or streams it held", () => {
  const series = runSeries(
    [
      result("Auto", 1, 100, { genTokens: 100, turn: 0 }),
      result("Auto", 1, 50, { genTokens: 300, turn: 1 }),
      result("Auto", 2, 80, { genTokens: 100, turn: 0 }),
    ],
    [{ label: "Auto", load: {} }],
  );
  assert.deepEqual(
    series[0].points.map((p) => [p.seq, Number(p.value.toFixed(3))]),
    [
      [2, Number((400 / (1 + 6)).toFixed(3))],
      [3, 80],
    ],
  );
  const concurrent = runSeries(
    [0, 1].map((k) =>
      result("2 parallel slots", 0, 90, { genTokens: 256, streams: 2, stream: k, wallMs: 2000 + k * 500 }),
    ),
    [{ label: "2 parallel slots", load: { n_parallel: 2 } }],
  );
  assert.deepEqual(concurrent.map((s) => s.points.map((p) => [p.seq, p.value])), [[[1, 512 / 2.5]]]);
});

test("a concurrent row isn't called ramping for being an aggregate", () => {
  // Three steady reps of two streams at 90 tok/s each: the aggregate is ~2× one stream, not a ramp.
  const rows = aggregate(
    [0, 1, 2].flatMap((rep) =>
      [0, 1].map((k) =>
        result("2 parallel slots", rep, 90, { genTokens: 256, streams: 2, stream: k, wallMs: 2900 }),
      ),
    ),
    [{ label: "2 parallel slots", load: { n_parallel: 2 } }],
    null,
  );
  assert.equal(rows[0].n, 3);
  assert.equal(rows[0].first?.toFixed(3), (512 / 2.9).toFixed(3));
  assert.deepEqual(rampingRows(rows), []);
});

test("a sweep holds the slots and KV chat served before it, not row 1's Auto pick", () => {
  // Chat ran 207616 ctx, 1 slot, f16 (no KV flag), MTP: the restore target. Row 1's Auto picked
  // 236800 ctx and 4 slots, which left no room for the drafter (R9700, Qwen4-35B-A3B).
  const chat = { parallel_slots: 1, cache_type_kv: null, cache_type_kv_served: "f16", context_length: 207616 };
  assert.deepEqual(heldFromChat("spec", {}, chat), {
    max_seq_length: 207616,
    n_parallel: 1,
    cache_type_kv: "f16",
  });
  // Their own axis is never held: the parallel sweep varies slots, the KV and context sweeps theirs.
  assert.deepEqual(heldFromChat("parallel", {}, chat), { max_seq_length: 207616, cache_type_kv: "f16" });
  assert.deepEqual(heldFromChat("kv", {}, chat), { max_seq_length: 207616, n_parallel: 1 });
  assert.deepEqual(heldFromChat("context", {}, chat), { n_parallel: 1, cache_type_kv: "f16" });
  assert.deepEqual(
    heldFromChat("spec", { max_seq_length: 8192, n_parallel: 2, cache_type_kv: "q8_0" }, chat),
    {},
  );
});

test("a reply without server timings still counts its tokens toward throughput", () => {
  assert.equal(completionTokens({ predicted_n: 256 }, 250), 256);
  assert.equal(completionTokens({}, 250), 250);
  assert.equal(completionTokens({}, 0), null);
  // No timings and no usage chunk: the count is unknown, never the number of streamed deltas.
  assert.equal(completionTokens({}, null), null);
  // Two streams, one without timings: both count, not 256 tokens over the slowest stream's wall.
  const [row] = aggregate(
    [0, 1].map((k) =>
      result("2 parallel slots", 0, k === 0 ? 90 : null, {
        genTokens: completionTokens(k === 0 ? { predicted_n: 256 } : {}, 256),
        clientTps: k === 0 ? null : 88,
        streams: 2,
        stream: k,
        wallMs: 2000,
      }),
    ),
    [],
    null,
  );
  assert.equal(row.mean, 256);
});

test("a parallel stream with no token count leaves its rep out instead of counting zero", () => {
  const rep = (n: number, missing: boolean) =>
    [0, 1].map((k) =>
      result("2 parallel slots", n, 90, {
        genTokens: missing && k === 1 ? completionTokens({}, null) : 256,
        streams: 2,
        stream: k,
        wallMs: 2000,
      }),
    );
  // Rep 0 is whole (512 tokens over 2 s); rep 1 has an unknown stream and drops out.
  const [row] = aggregate([...rep(0, false), ...rep(1, true)], [], null);
  assert.equal(row.mean, 256);
  assert.equal(row.n, 1);
  // Every rep unknown: no throughput to show, so no row rather than one stream's decode rate.
  assert.deepEqual(aggregate(rep(0, true), [], null), []);
});

test("a sweep leaves chat's settings byte-identical", async () => {
  const { holdChatSettings, HELD_CHAT_KEYS } = await import(
    "../src/features/benchmarks/lib/chat-hold.ts"
  );
  let state: Record<string, unknown> = {
    toolsEnabled: true,
    codeToolsEnabled: true,
    mcpEnabledForChat: true,
    reasoningEnabled: true,
    reasoningEffort: "low",
    permissionMode: "off",
    supportsTools: true,
    reasoningStyle: "enable_thinking_effort",
    reasoningEffortLevels: ["low", "medium", "high"],
    params: { checkpoint: "unsloth/Qwen4-35B-A3B-GGUF" },
  };
  const listeners = new Set<(s: Record<string, unknown>) => void>();
  const store = {
    getState: () => state,
    setState: (p: Record<string, unknown>) => {
      state = { ...state, ...p };
      for (const l of listeners) l(state);
    },
    subscribe: (l: (s: Record<string, unknown>) => void) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
  };
  const before = JSON.stringify(Object.fromEntries(HELD_CHAT_KEYS.filter((k) => k in state).map((k) => [k, state[k]])));
  const hold = holdChatSettings(store);
  // Chat adopts a mid-reload status: no tool support, so every pill goes off.
  store.setState({
    supportsTools: false,
    toolsEnabled: false,
    codeToolsEnabled: false,
    mcpEnabledForChat: false,
    reasoningStyle: "enable_thinking",
    reasoningEffortLevels: [],
  });
  assert.equal(state.toolsEnabled, true);
  assert.equal(state.reasoningStyle, "enable_thinking_effort");
  // A field the hold doesn't own still moves (the restore's own load result).
  store.setState({ params: { checkpoint: "unsloth/Qwen4-35B-A3B-GGUF", maxSeqLength: 207616 } });
  assert.deepEqual(state.params, { checkpoint: "unsloth/Qwen4-35B-A3B-GGUF", maxSeqLength: 207616 });
  hold.release();
  const after = JSON.stringify(Object.fromEntries(HELD_CHAT_KEYS.filter((k) => k in state).map((k) => [k, state[k]])));
  assert.equal(after, before);
  store.setState({ toolsEnabled: false });
  assert.equal(state.toolsEnabled, false);
});

test("draft accept shows its basis, so a row that rarely drafts doesn't read like MTP", () => {
  // Ngram on a chat session: 2 of 4 turns drafted at all, 55 of 95 drafted tokens accepted.
  const [ngram] = aggregate(
    [
      result("Ngram", 1, 77, { turn: 0, draftN: 0, draftAccepted: 0 }),
      result("Ngram", 1, 77, { turn: 1, draftN: 60, draftAccepted: 40 }),
      result("Ngram", 1, 77, { turn: 2, draftN: 35, draftAccepted: 15 }),
      result("Ngram", 1, 77, { turn: 3, draftN: null, draftAccepted: null }),
    ],
    [],
    null,
  );
  assert.equal(acceptText(ngram), "58% · 55/95 drafted, 2 of 4 turns");
  const [mtp] = aggregate([result("MTP 2", 0, 114, { draftN: 100, draftAccepted: 58 })], [], null);
  assert.equal(acceptText(mtp), "58% · 58/100 drafted, 1 of 1 run");
  const [off] = aggregate([result("off", 0, 76)], [], null);
  assert.equal(acceptText(off), "");
});

test("chat's fixed seed is named with the prompt cache it turns off", () => {
  const base = { tools: [], mcp: false, rag: false, reasoning: null, systemPrompt: false, permissionMode: null };
  assert.equal(chatFeaturesText({ ...base, seed: 3407 }), "tools off · no system prompt · seed 3407, prompt cache off (fixed seed)");
  assert.equal(chatFeaturesText({ ...base, seed: null }), "tools off · no system prompt");
  // 4294967295 is llama.cpp's "draw one", which keeps the cache on.
  assert.equal(chatFeaturesText({ ...base, seed: 4294967295 }), "tools off · no system prompt");
});

test("a generation timeout is a slow stop, a memory error is not", () => {
  assert.deepEqual(generationStop(true, "A generation took over 2 min, so it was stopped"), {
    limited: true,
    slow: true,
  });
  assert.deepEqual(generationStop(false, "CUDA error: out of memory"), { limited: true, slow: false });
  assert.deepEqual(generationStop(true, "hipMalloc failed"), { limited: true, slow: false });
  assert.deepEqual(generationStop(false, "connection reset"), { limited: false, slow: false });
});

test("lanes stay on the first prompt unless prompts rotate", () => {
  assert.deepEqual([0, 1, 2, 3].map((k) => lanePromptIndex(false, 2, k, 4)), [0, 0, 0, 0]);
  assert.deepEqual([0, 1, 2, 3].map((k) => lanePromptIndex(true, 1, k, 4)), [1, 2, 3, 0]);
});

const NGRAM: Variant = { label: "Ngram", load: { speculative_type: "ngram" } };
const MTP2: Variant = { label: "MTP · 2 draft tokens", load: { speculative_type: "mtp", spec_draft_n_max: 2 } };
const PAIR2: Variant = { label: "MTP + ngram · 2 draft tokens", load: { speculative_type: "mtp+ngram", spec_draft_n_max: 2 } };

// The R9700 Chat session shape: MTP and MTP + ngram 3% apart with overlapping reps, ngram never drafting.
function r9700Results(): RunResult[] {
  return [
    ...[71.9, 72.8, 73.7].map((tps, i) => result(OFF.label, i, tps)),
    ...[72.1, 72.8, 73.5].map((tps, i) => result(NGRAM.label, i, tps)),
    ...[112.0, 116.5, 121.0].map((tps, i) => result(MTP2.label, i, tps, { draftN: 180, draftAccepted: 150 })),
    ...[109.0, 113.0, 117.0].map((tps, i) => result(PAIR2.label, i, tps, { draftN: 180, draftAccepted: 149 })),
  ];
}

test("rows whose rep ranges overlap tie, and a clear gap with tight reps does not", () => {
  assert.equal(tied({ mean: 116.5, min: 112, max: 121 }, { mean: 108, min: 104, max: 112.5 }), true);
  assert.equal(tied({ mean: 116.5, min: 115, max: 118 }, { mean: 108, min: 107, max: 109 }), false);
  // Single reps have no spread, so only the margin can make them a tie.
  assert.equal(tied({ mean: 100, min: 100, max: 100 }, { mean: 98, min: 98, max: 98 }), true);
  assert.equal(tied({ mean: 100, min: 100, max: 100 }, { mean: 90, min: 90, max: 90 }), false);
});

test("a row inside the baseline's spread reads as a tie, not a win", () => {
  const rows = aggregate(r9700Results(), [OFF, NGRAM, MTP2, PAIR2], MTP2.label);
  const pair = rows.find((r) => r.label === PAIR2.label);
  const off = rows.find((r) => r.label === OFF.label);
  assert.equal(pair?.tie, true);
  assert.equal(vsBaselineText(pair as AggRow), "tie (\u22123%)");
  assert.equal(off?.tie, false);
  assert.equal(vsBaselineText(off as AggRow), "\u221237%");
});

test("auto-tune takes the simpler row when the faster one is inside its spread, and a sweep keeps the fastest", () => {
  const variants = [OFF, NGRAM, MTP2, PAIR2];
  // MTP + ngram is nominally fastest here, but its reps overlap MTP alone (8% apart, beyond the margin).
  const results = [
    ...[72, 73, 74].map((tps, i) => result(OFF.label, i, tps)),
    ...[72, 73, 74].map((tps, i) => result(NGRAM.label, i, tps)),
    ...[100, 110, 120].map((tps, i) => result(MTP2.label, i, tps)),
    ...[105, 119, 133].map((tps, i) => result(PAIR2.label, i, tps)),
  ];
  const rows = aggregate(results, variants, OFF.label);
  assert.equal(rows[0].label, PAIR2.label);
  const verdict = simplestTied(rows, variants);
  assert.equal(verdict?.pick.label, MTP2.label);
  assert.equal(verdict?.fastest?.label, PAIR2.label);
  // The speedup is the shown row's own, whichever of the two that is.
  for (const [sweep, best, other] of [
    ["tune", MTP2, PAIR2],
    ["spec", PAIR2, MTP2],
  ] as const) {
    const hl = highlights(rows, { sweep, variants });
    assert.equal(hl.best?.label, best.label);
    assert.equal(hl.tiedWith?.label, other.label);
    assert.equal(hl.speedup, (hl.best?.mean ?? 0) / (hl.baseline?.mean ?? 1));
  }
  // Tight reps and a real gap keep the faster, more complex row.
  const clear = aggregate(
    [
      ...[110, 111, 112].map((tps, i) => result(MTP2.label, i, tps)),
      ...[130, 131, 132].map((tps, i) => result(PAIR2.label, i, tps)),
    ],
    variants,
    null,
  );
  assert.equal(simplestTied(clear, variants)?.pick.label, PAIR2.label);
});

test("the headline won't call a win when the fastest row ties the baseline", () => {
  const rows = aggregate(r9700Results(), [OFF, NGRAM, MTP2, PAIR2], MTP2.label);
  assert.equal(
    headline(rows),
    "Nothing beats MTP · 2 draft tokens on this model.",
  );
  const flipped = aggregate(r9700Results(), [OFF, NGRAM, MTP2, PAIR2], PAIR2.label);
  assert.match(headline(flipped) ?? "", /^Nothing clearly beats/);
});

test("an idle ngram row turns the combined row's note and the sweep note on", () => {
  const run = { config: { promptSet: "session" } } as BenchRun;
  const rows = aggregate(r9700Results(), [OFF, NGRAM, MTP2, PAIR2], OFF.label);
  const pair = rows.find((r) => r.label === PAIR2.label) as AggRow;
  assert.equal(pair.drafted, 540);
  assert.equal(pair.accepted, 447);
  assert.equal(
    drafterNote(pair, rows),
    "ngram drafted nothing on these prompts; this row measures MTP plus the ngram lookup cost",
  );
  assert.equal(drafterNote(rows.find((r) => r.label === MTP2.label) as AggRow, rows), "");
  // aggregate fills the same note in, so a chart showing only some rows still carries it.
  assert.equal(pair.draftNote, drafterNote(pair, rows));
  assert.match(ngramIdleNote(run, rows), /repeats text already in the context.*Code prompt set/);
});

test("once ngram drafts, the combined row only says its counts are shared", () => {
  const results = r9700Results().map((r) =>
    r.variant === NGRAM.label ? { ...r, draftN: 40, draftAccepted: 12 } : r,
  );
  const run = { config: { promptSet: "code" } } as BenchRun;
  const rows = aggregate(results, [OFF, NGRAM, MTP2, PAIR2], OFF.label);
  const pair = rows.find((r) => r.label === PAIR2.label) as AggRow;
  assert.match(drafterNote(pair, rows), /count MTP and ngram together/);
  assert.equal(ngramIdleNote(run, rows), "");
  // A client-timed ngram row can't prove it drafted nothing.
  const blind = aggregate(
    r9700Results().map((r) => (r.variant === NGRAM.label ? { ...r, tps: null, clientTps: 72 } : r)),
    [OFF, NGRAM, MTP2, PAIR2],
    OFF.label,
  );
  assert.equal(ngramIdleNote(run, blind), "");
});

test("the markdown export carries the tie, the combined-row note and the idle note", () => {
  const run: BenchRun = {
    id: "r",
    createdAt: 0,
    finishedAt: 1,
    model: "m.gguf",
    ggufVariant: null,
    kv: null,
    context: null,
    config: {
      sweep: "tune",
      variants: [OFF, NGRAM, MTP2, PAIR2],
      baseline: MTP2.label,
      promptSet: "session",
      customPrompt: "",
      rotatePrompts: true,
      maxTokens: 256,
      warmup: 0,
      repetitions: 3,
      temperature: 0,
      seed: 0,
      restoreAfter: true,
    },
    meta: {},
    outcomes: [],
    results: r9700Results(),
  };
  const md = toMarkdown(run, aggregate(run.results, run.config.variants, MTP2.label));
  assert.match(md, /\| MTP \+ ngram · 2 draft tokens \| [\d.]+ tok\/s \(109\.0–117\.0\) \| tie \(\u22123%\) \|/);
  assert.match(md, /this row measures MTP plus the ngram lookup cost/);
  assert.match(md, /Ngram drafted nothing in this sweep/);
});

test("off and ngram rows drop chat's draft model, so llama.cpp can't infer a drafter from it", () => {
  const chatArgs = ["--model-draft", "/m/draft.gguf", "-hfd=org/drafter", "--jinja"];
  const sent = (v: Variant) =>
    variantLoad({ model_path: "m.gguf", llama_extra_args: chatArgs }, v).llama_extra_args;
  assert.deepEqual(sent(OFF), ["--jinja"]);
  assert.deepEqual(sent(NGRAM), ["--jinja"]);
  // Rows that draft with a model keep it: it may be the drafter they measure.
  assert.deepEqual(sent(MTP2), chatArgs);
  assert.deepEqual(sent(PAIR2), chatArgs);
});

test("a parallel row's spill check reads its throughput across streams, not one lane", () => {
  // Earlier single-stream row ran 100 tok/s; four lanes at 18 tok/s each are each under a fifth of it.
  const lanes = [0, 1, 2, 3].map((k) =>
    result("4 parallel slots", 0, 18, { streams: 4, stream: k, genTokens: 256, wallMs: 2000 }),
  );
  assert.equal(spilled(18, false, 100), true);
  const total = repRate(lanes, true);
  assert.equal(total, 512);
  assert.equal(spilled(total ?? 0, false, 100), false);
  // The absolute floor and the warm-up exemption still hold.
  assert.equal(spilled(1.5, true, 0), true);
  assert.equal(spilled(15, true, 100), false);
  // A 10 s prompt before 200 tok/s of decoding is slow, not spilled.
  assert.equal(spilled(1.6, true, 0, 200), false);
  assert.equal(spilled(1.6, true, 0, 1.9), true);
  assert.equal(spilled(0, false, 100), false);
});

test("a held speculative mode keeps chat's draft minimum, a row's own mode drops it", () => {
  const base: LoadPayload = { model_path: "m.gguf", llama_extra_args: ["--spec-draft-n-min", "2", "--spec-draft-n-max", "5"] };
  const pin = { speculative_type: "mtp", spec_draft_n_max: 5 };
  const kv = withPin({ label: "KV cache q4_0", load: { cache_type_kv: "q4_0" } }, pin);
  assert.deepEqual(variantLoad(base, kv, true).llama_extra_args, ["--spec-draft-n-min", "2"]);
  assert.deepEqual(variantLoad(base, MTP3).llama_extra_args, []);
});

test("streams that barely overlap are timed over the whole rep", () => {
  const variant: Variant = { label: "2 parallel slots", load: { n_parallel: 2 } };
  // 1 s each, the second starting as the first ends: 512 tokens over 2 s, not over 1 s.
  const list = [0, 1].map((k) =>
    result("2 parallel slots", 1, 300, { streams: 2, stream: k, wallMs: 1000, at: 10_000 + k * 1000 }),
  );
  assert.equal(repRate(list, true), 256);
  assert.equal(aggregate(list, [variant], null)[0].mean, 256);
});

test("a slots sweep left with its one-slot row still counts wall time", () => {
  const variant: Variant = { label: "1 parallel slot", load: { n_parallel: 1 } };
  const row = result(variant.label, 1, 200, { streams: 1, genTokens: 16, wallMs: 2000 });
  assert.equal(aggregate([row], [variant], null)[0].mean, 8);
  assert.equal(runSeries([row], [variant])[0].points[0].value, 8);
});

test("running out of system RAM is not running out of VRAM", () => {
  const host =
    "This model and context need about 40 GB of commit (RAM plus page file) outside the GPU, and only about 12 GB is free after keeping 2 GB for the rest of the system, so Windows would run out of memory part way through the load.";
  assert.equal(looksOutOfMemory(host), true);
  assert.equal(looksOutOfVram(host), false);
  assert.equal(looksOutOfVram("cudaMalloc failed: out of memory"), true);
  assert.equal(looksOutOfVram("Chat completion answered 400: model not loaded"), false);
});

test("a sweep that holds chat's own --spec-type leaves it alone", () => {
  const base = { max_seq_length: 8192, llama_extra_args: ["--spec-type", "draft-mtp", "--spec-type", "ngram-mod"] };
  const served = { speculative_type: null, speculative_type_served: "draft-mtp,ngram-mod", spec_draft_n_max_served: 3 };
  assert.deepEqual(pinFromServed("kv", base, served), {});
  assert.equal(pinFromServed("kv", { max_seq_length: 8192 }, served).speculative_type, "mtp+ngram");
});

test("a speculative mode forced in chat is held, and a row that lost it is skipped", () => {
  const chat = { speculative_type: "mtp", speculative_type_served: "draft-mtp", spec_draft_n_max_served: 2 };
  const pin = heldFromChat("context", { speculative_type: "mtp" }, chat);
  assert.deepEqual(pin, { speculative_type: "mtp", spec_draft_n_max: 2 });
  // Changed in the sheet since chat loaded: the sheet wins.
  assert.deepEqual(heldFromChat("context", { speculative_type: "off" }, chat), {});
  assert.deepEqual(heldFromChat("context", { speculative_type: "mtp", spec_draft_n_max: 4 }, chat), {});
  // The mode chat asked for never ran, so the rows hold what did.
  assert.deepEqual(
    heldFromChat("context", { speculative_type: "mtp" }, { ...chat, speculative_type_served: "ngram-mod" }),
    { speculative_type: "ngram", spec_draft_n_max: null },
  );
  const row = withPin({ label: "Context 16K", load: { max_seq_length: 16384 } }, pin);
  const fell = { ...chat, speculative_type_served: "default", spec_fallback_reason: "runtime_error" };
  assert.equal(servedMismatch(row, fell), "llama-server refused the drafter at start-up");
});

test("an offload sweep switches to a picked model on Auto fit, not chat's placement", () => {
  const rows = offloadVariants({ layers: 48, moeLayers: 0 }).slice(-1);
  const chat = { model_path: "big.gguf", gpu_memory_mode: "manual" as const, gpu_layers: 99, llama_extra_args: ["-ngl", "99"] };
  const sent = variantLoad(chat, switchVariant("offload", rows));
  assert.deepEqual([sent.gpu_memory_mode, sent.gpu_layers, sent.llama_extra_args], ["auto", -1, []]);
  const context: Variant = { label: "4K", load: { max_seq_length: 4096 } };
  assert.equal(switchVariant("context", [context]), context);
});

test("a row must match the first measured one in every setting it doesn't vary", () => {
  const first = {
    speculative_type: "mtp",
    speculative_type_served: "draft-mtp",
    spec_draft_n_max_served: 2,
    cache_type_kv_served: "q4_0",
    spec_draft_cache_type_served: "f16",
    parallel_slots: 2,
    context_length: 8192,
  };
  const check = (load: Variant["load"], st: object, sweep: SweepKind = "context", base = {}) =>
    heldMismatch(sweep, base, { label: "row", load }, first, { ...first, ...st });
  const ctx = { max_seq_length: 16384 };
  assert.equal(check(ctx, { context_length: 16384 }), null);
  assert.equal(
    check(ctx, { cache_type_kv_served: "q4_0/f16" }),
    "The server ran KV q4_0/f16 instead of the q4_0 the other rows ran",
  );
  assert.match(check(ctx, { speculative_type_served: "ngram-mod" }) ?? "", /speculation ngram instead of the MTP/);
  const eagle = { speculative_type_served: "draft-eagle3" };
  assert.match(
    heldMismatch("context", {}, { label: "row", load: ctx }, eagle, { speculative_type_served: "default" }) ?? "",
    /llama.cpp default instead of the EAGLE-3/,
  );
  assert.match(check(ctx, { spec_draft_n_max_served: 3 }) ?? "", /draft depth 3 instead of the 2/);
  assert.match(check(ctx, { spec_draft_cache_type_served: "q4_0" }) ?? "", /draft KV/);
  assert.match(check(ctx, { parallel_slots: 1 }) ?? "", /parallel slots 1/);
  assert.match(check({ n_parallel: 4 }, { parallel_slots: 4, context_length: 4096 }, "parallel") ?? "", /context 4096/);
  // A row's own setting, and what follows from it, is what the sweep measures.
  assert.equal(check({ cache_type_kv: "f16" }, { cache_type_kv_served: "f16", spec_draft_cache_type_served: "q8_0" }, "kv"), null);
  assert.equal(check({ speculative_type: "off" }, { speculative_type_served: "none", spec_draft_n_max_served: null }, "spec"), null);
  // Auto-tune leaves slots and KV to Auto, unless chat set the KV.
  const tuned = { speculative_type: "off" };
  assert.equal(check(tuned, { parallel_slots: 4, cache_type_kv_served: "f16" }, "tune"), null);
  assert.match(check(tuned, { cache_type_kv_served: "f16" }, "tune", { cache_type_kv: "q4_0" }) ?? "", /KV f16/);
});

test("a context the server clamped is held where it landed", () => {
  assert.equal(pinFromServed("kv", { max_seq_length: 131072 }, { context_length: 61440 }).max_seq_length, 61440);
  assert.equal(pinFromServed("kv", { max_seq_length: 8192 }, { context_length: 8192 }).max_seq_length, undefined);
});

test("a sweep is named like the Run Settings field it varies", () => {
  const en = readFileSync(
    new URL("../src/i18n/locales/en.ts", import.meta.url),
    "utf8",
  );
  assert.equal(SWEEP_TITLE.kv, "KV Cache Dtype");
  assert.equal(SWEEP_TITLE.spec, "Speculative Decoding");
  assert.equal(SWEEP_TITLE.parallel, "Parallel Slots");
  assert.equal(SWEEP_TITLE.context, "Context");
  for (const k of ["kv", "spec", "parallel", "context"] as const)
    assert.ok(en.includes(`label: "${SWEEP_TITLE[k]}"`), k);
});

test("live progress counts reps once and owes nothing for a row that failed", () => {
  const row = (label: string, state: string) => ({ label, state });
  const rep = (variant: string, n: number, turn = 0) => ({ variant, rep: n, turn });
  const run = {
    config: { variants: [{}, {}, {}], warmup: 1, repetitions: 3 },
    outcomes: [row("off", "done"), row("mtp", "error"), row("ngram", "running")],
    // Two turns of one session are one rep.
    results: [0, 1, 2, 3].flatMap((n) => [rep("off", n, 0), rep("off", n, 1)]).concat(rep("mtp", 0)),
  } as unknown as BenchRun;
  assert.deepEqual(runProgress(run), {
    current: "ngram",
    index: 2,
    done: 5,
    total: 12,
    fraction: 8 / 12,
  });
});

test("the running card names the step, not the row again", () => {
  const row = "MTP · 3 draft tokens";
  assert.equal(stepText(`${row} · run 1/3`, row), "Run 1 of 3");
  assert.equal(stepText(`Loading ${row}`, row), "Loading the model");
  assert.equal(stepText("Stopping after the current step", row), "Stopping after the current step");
});

test("time left waits for a tenth of the run, then rounds", () => {
  assert.equal(timeLeft(60_000, 0.05), null);
  assert.equal(timeLeft(60_000, 0.8), "Under a minute left");
  assert.equal(timeLeft(120_000, 0.25), "About 6 min left");
  assert.equal(timeLeft(3_600_000, 0.4), "About 1.5 hr left");
  assert.equal(timeLeft(60_000, 1), null);
});

test("a context every row was served with is said once, over the table", () => {
  const same = { a: "256K ctx \u00b7 MTP \u00d72", b: "256K ctx \u00b7 no drafting" };
  assert.deepEqual(sharedContext(same), {
    context: "256K ctx",
    notes: { a: "MTP \u00d72", b: "no drafting" },
  });
  // A context sweep differs per row, and a row that is only its context keeps it.
  const differs = { a: "4K ctx \u00b7 MTP", b: "8K ctx \u00b7 MTP" };
  assert.deepEqual(sharedContext(differs), { context: null, notes: differs });
  const bare = { a: "8K ctx", b: "8K ctx" };
  assert.deepEqual(sharedContext(bare), { context: null, notes: bare });
});

test("the setup card counts chat's tools, and the export names them", () => {
  const f = { tools: ["python", "web_search"], mcp: true, rag: false, reasoning: "on", systemPrompt: false, permissionMode: null };
  assert.equal(chatFeaturesShort(f), "2 tools \u00b7 MCP \u00b7 thinking on");
  assert.match(chatFeaturesText(f), /tools python, web_search/);
  assert.equal(chatFeaturesShort({ ...f, tools: [], mcp: false, reasoning: null }), "No tools");
});

test("rows left out for one reason share a line", () => {
  assert.deepEqual(
    groupReasons([
      { label: "MTP ×1", reason: "no drafter" },
      { label: "All on GPU", reason: "out of memory" },
      { label: "MTP ×2", reason: "no drafter" },
      { label: "Ngram" },
    ]),
    [
      { labels: ["MTP ×1", "MTP ×2"], reason: "no drafter" },
      { labels: ["All on GPU"], reason: "out of memory" },
      { labels: ["Ngram"], reason: "" },
    ],
  );
});

test("a row that sits in RAM on purpose isn't said to have spilled out of VRAM", () => {
  const manual = (gpu_layers: number, n_cpu_moe = 0) =>
    ({ gpu_memory_mode: "manual", gpu_layers, n_cpu_moe }) as Variant["load"];
  for (const load of [manual(12), manual(999, 24)])
    assert.match(tooSlowReason(1.8, load), /^ran at 1\.8 tok\/s, too slow to use with this much of the model in RAM/);
  for (const load of [manual(999), {}])
    assert.match(tooSlowReason(1.8, load), /usually means it spilled out of VRAM/);
});

test("CSV quotes a saved field with a bare carriage return", () => {
  const row = { ...result(MTP3.label, 1, 35), tools: "first\rsecond" };
  const csv = toCsv({ results: [row], outcomes: [] } as unknown as BenchRun);
  assert.ok(csv.includes(',"first\rsecond",'));
});
