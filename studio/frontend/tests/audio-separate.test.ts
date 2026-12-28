// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { listsOn } from "./helpers/audio-workspace.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { orderStems, stemLabel } = await import(
  "../src/features/audio/separation-stems.ts"
);
const {
  SEPARATE_MAX_SECONDS,
  estimateSeparateSeconds,
  overlapReloads,
  overlapRequest,
  roformerOverlapLogic,
  separateBlocker,
  separateCpuWarning,
  separatePresentation,
  separateRunOptions,
  separateVerb,
} = await import("../src/features/audio/separate-policy.ts");
const { buildAudioRunBody } = await import(
  "../src/features/audio/audio-run-request.ts"
);
const {
  AUDIO_CPP_MODELS,
  AUDIO_CPP_SEP_AUDIO_TYPE,
  audioCppModelFor,
  audioCppModelSpeaks,
  audioCppWorkflowsFor,
} = await import("../src/features/audio/audio-cpp-catalog.ts");
const { pageModels } = await import("../src/features/audio/page-models.ts");
const { isTtsAudioType } = await import(
  "../src/features/audio/audio-page-policy.ts"
);
const { loadedAudioKind } = await import(
  "../src/features/audio/audio-workspace-utils.ts"
);

test("stems show in a fixed order with readable names", () => {
  assert.deepEqual(orderStems(["other", "bass", "drums", "vocals"]), [
    "vocals",
    "drums",
    "bass",
    "other",
  ]);
  assert.deepEqual(orderStems(["instrumental", "zzz", "vocals", "aaa"]), [
    "vocals",
    "instrumental",
    "zzz",
    "aaa",
  ]);
  assert.equal(stemLabel("lead_guitar"), "Lead guitar");
  assert.equal(stemLabel(""), "Stem");
});

test("Generate says what the track needs, in order", () => {
  const source = {
    kind: "input" as const,
    id: "i",
    name: "a.wav",
    durationS: 30,
  };
  const base = {
    source,
    sourceBusy: false,
    sourceExpired: false,
    sourceError: null,
  };
  const long = { ...source, durationS: 601 };
  const cases: [
    Partial<Parameters<typeof separateBlocker>[0]>,
    string | null,
    RegExp | string | null,
  ][] = [
    [{}, null, null],
    [{ source: { ...source, durationS: SEPARATE_MAX_SECONDS } }, null, null],
    [{ sourceBusy: true, sourceError: "x", source: null }, "source-busy", null],
    [{ sourceError: "Not audio.", source: null }, "source-error", "Not audio."],
    [
      { source: null, sourceExpired: true },
      "source",
      "Add a recording.",
    ],
    [
      { sourceExpired: true, source: long },
      "source-expired",
      "This recording expired. Add it again.",
    ],
    [{ source: long }, "too-long", /up to 10 minutes.*10:01/],
  ];
  for (const [patch, kind, reason] of cases) {
    const blocker = separateBlocker({ ...base, ...patch });
    assert.equal(blocker?.kind ?? null, kind, JSON.stringify(patch));
    if (typeof reason === "string") {
      assert.equal(blocker?.reason, reason);
    }
    if (reason instanceof RegExp) {
      assert.match(blocker?.reason ?? "", reason);
    }
  }
});

test("the estimate follows the model, the length and the overlap", () => {
  const cases: [string, number | null, boolean, number | null][] = [
    ["htdemucs", 180, true, 9],
    ["bs_roformer", 180, true, 13],
    ["bs_roformer", 180, false, 6],
    ["htdemucs", 1, true, 1],
    ["unknown", 180, true, null],
    ["htdemucs", null, true, null],
  ];
  for (const [family, seconds, overlap, want] of cases) {
    assert.equal(
      estimateSeparateSeconds(family, seconds, overlap),
      want,
      `${family} ${seconds} ${overlap}`,
    );
  }
  assert.match(separateCpuWarning("bs_roformer", "cpu") ?? "", /very slow/);
  assert.equal(separateCpuWarning("bs_roformer", "auto"), null);
  // The per-second rate was measured on HTDemucs only; other models get no promise.
  assert.match(separateCpuWarning("htdemucs", "cpu") ?? "", /a second per second/);
  assert.doesNotMatch(separateCpuWarning("audiosr", "cpu") ?? "", /second per second/);
  assert.match(separateCpuWarning("audiosr", "cpu") ?? "", /slower on the CPU/);
});

test("Overlap off asks for one pass; on sends nothing; a change is a reload", () => {
  assert.deepEqual(overlapRequest({ overlap: false }), {
    options: { num_overlap: 1 },
  });
  assert.deepEqual(overlapRequest({ overlap: true }), {});
  assert.deepEqual(overlapRequest(undefined), {});
  const reloads: [boolean | undefined, boolean, boolean][] = [
    [undefined, true, false],
    [undefined, false, true],
    [false, false, false],
    [false, true, true],
  ];
  for (const [loaded, wanted, want] of reloads) {
    assert.equal(overlapReloads(loaded, wanted), want);
  }
  assert.deepEqual(roformerOverlapLogic.initial([]), { overlap: true });
});

test("progress copy names the separation phases", () => {
  const p = { status: "Generating audio…", actionLabel: "Stop", canStop: true };
  assert.equal(
    separatePresentation(p, "generating", false)?.status,
    "Separating…",
  );
  assert.match(
    separatePresentation(p, "generating", true)?.status ?? "",
    /Reloading/,
  );
  assert.equal(
    separatePresentation(p, "finishing", false)?.status,
    "Saving stems…",
  );
  assert.equal(separatePresentation(null, "generating", false), null);
});

test("a separate run sends the source and options only", () => {
  const body = {
    workflow: "separate" as const,
    inputs: { source: { input_id: "abc" } },
    options: { num_overlap: 1 },
  };
  assert.deepEqual(buildAudioRunBody({ ...body, seed: undefined }), body);
  assert.equal(buildAudioRunBody({ workflow: "speak", text: "hi" }).text, "hi");
});

test("separation rows list only on Separate; sep catalog models only separate", () => {
  const pages = ["speak", "clone", "music", "separate", "transcribe"] as const;
  const on = (row: Parameters<typeof listsOn>[0]) =>
    pages.filter((page) => listsOn(row, page));
  assert.deepEqual(on({ audioWorkflows: ["separate"] }), ["separate"]);
  assert.deepEqual(on({ audioType: AUDIO_CPP_SEP_AUDIO_TYPE }), ["separate"]);
  assert.deepEqual(on({ id: "audio-cpp/audio.cpp-gguf/HTDemucs-GGUF" }), [
    "separate",
  ]);
  assert.equal(
    on({ task: "text-to-speech", audioType: "audiocpp_tts" }).includes(
      "separate",
    ),
    false,
  );
  assert.equal(on({}).includes("separate"), false);
  const seps = AUDIO_CPP_MODELS.filter((model) => model.task === "sep");
  for (const model of seps) {
    assert.deepEqual(audioCppWorkflowsFor(model), ["separate"]);
    assert.equal(audioCppModelSpeaks(model.id), false);
  }
});

test("a filter (voice, restore) names what it does and saves one file", () => {
  assert.equal(separateVerb("voice"), "Isolating the voice");
  assert.equal(separateVerb("restore"), "Restoring");
  assert.equal(separateVerb("stems"), "Separating");
  assert.equal(separateVerb(null), "Separating");
  const shown = { title: "t", subtitle: "s", status: "x" } as never;
  assert.equal(separatePresentation(shown, "finishing", false, "restore")?.status, "Saving…");
  assert.equal(separatePresentation(shown, "finishing", false, "stems")?.status, "Saving stems…");
});

test("a run merges the spec options over the tool panels', and sends none when empty", () => {
  assert.equal(separateRunOptions(undefined, {}), undefined);
  assert.deepEqual(separateRunOptions({ num_overlap: 1 }, {}), { num_overlap: 1 });
  assert.deepEqual(separateRunOptions(undefined, { audio_chunk_duration_sec: 5 }), {
    audio_chunk_duration_sec: 5,
  });
});

test("Separate lists its models grouped by goal: stems, voice, restore, speakers", () => {
  const rows = AUDIO_CPP_MODELS.filter((model) => model.task === "sep")
    .reverse()
    .map((model) => ({ id: model.id }));
  const goals = pageModels("separate", rows, { isMac: false }).map(
    (row) => audioCppModelFor(row.id)?.goal ?? "stems",
  );
  const order = ["stems", "voice", "restore", "speakers"];
  assert.deepEqual(
    goals,
    [...goals].sort((a, b) => order.indexOf(a) - order.indexOf(b)),
  );
});

test("a loaded separation model is a main-slot audio model", () => {
  assert.equal(isTtsAudioType("audiocpp_sep"), true);
  assert.equal(isTtsAudioType("audiocpp_sep", true), true);
  assert.equal(loadedAudioKind("audiocpp_sep"), "separation");
});

test("host and page wiring for Separate", () => {
  const host = readSrc("features/audio/audio-page.tsx");
  assert.match(host, /ttsWorkflow === "separate"\s*\? separate\.blocker/);
  const generation = readSrc("features/audio/hooks/use-separate-generation.ts");
  assert.match(generation, /show\(\{[^}]*workflow: "separate"/);
  const boxes = readSrc("features/audio/simple/tool-boxes.tsx");
  const box = boxes.slice(boxes.indexOf("export function SeparateBox("));
  assert.match(box, /seconds=\{SEPARATE_MAX_SECONDS\}/);
});
