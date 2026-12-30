// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** /video/download-plan refuses unsupported precision; omit it and GBs stage before load refuses. */

import assert from "node:assert/strict";
import test from "node:test";

import { videoReapplyTarget } from "../src/features/video/video-reapply.ts";
import { readSrc } from "./helpers/kit.ts";

const source = readSrc("features/video/video-page.tsx");

test("the video download plan is asked with the selected precision", () => {
  const call = source.slice(
    source.indexOf("=> getVideoDownloadPlan({"),
    source.indexOf("=> getVideoDownloadPlan({") + 900,
  );
  assert.ok(call.length > 0, "the plan call must exist");
  assert.ok(
    call.includes("transformer_quant: advanced.transformer_quant"),
    "the plan must use the precision snapshot",
  );
  const snapshot = source.slice(
    source.indexOf("const currentLoadAdvanced = useCallback("),
    source.indexOf("const handleLoad = useCallback("),
  );
  assert.ok(snapshot.includes("loadControlsRef.current"));

  assert.ok(snapshot.includes('kind === "pipeline"'));
});

test("the staged plan pins its controls through the eventual load", () => {
  const flow = source.slice(
    source.indexOf("const loadOrStage = useCallback("),
    source.indexOf("// A GGUF pick can arrive"),
  );
  const advancedAt = flow.indexOf("let advanced = currentLoadAdvanced(repoId, opts, familyOverrideRequired);");
  const planAt = flow.indexOf("const plan = await planFor(opts.displayRepoId ?? repoId, opts, advanced);");
  assert.ok(advancedAt >= 0, "the staged flow must compute the advanced snapshot");
  assert.ok(planAt >= 0, "the staged flow must request the download plan");
  assert.ok(advancedAt < planAt, "the snapshot must precede the plan request");
  assert.match(flow, /pendingStagedLoad\.current = \{\s*repoId,\s*opts,\s*advanced,/);
  assert.ok(source.includes("pending.opts, pending.advanced"));

  assert.match(flow, /handleLoadRef\.current\(repoId, opts, advanced[,)]/);
});

test("nothing downloads before its size was accepted, or when no size could be read", () => {
  const flow = source.slice(source.indexOf("const loadOrStage = useCallback("), source.indexOf("// A GGUF pick can arrive"));
  const asked = flow.indexOf("await requestConsent({");
  assert.ok(asked > 0 && asked < flow.indexOf("stage(entries);"));
  assert.match(flow, /if \(!choice\) \{\s*setPlannedPrecisionOptions\(null\);\s*return false;/);
  assert.equal(flow.match(/advanced = \{ \.\.\.advanced, local_files_only: true \};/g)?.length, 2);
  assert.ok(source.includes("local_files_only: advanced.local_files_only,"));
});

test("the video picker resolves the full GGUF footprint", () => {
  assert.ok(source.includes("const resolveDownloadFootprint = useCallback("));
  assert.ok(source.includes("const requiredBytes = plan.required_bytes"));
  assert.ok(source.includes("resolveDownloadFootprint={resolveDownloadFootprint}"));
});
test("the staged plan carries the memory request too", () => {
  assert.equal(source.match(/memory_mode: advanced\.memory_mode/g)?.length, 3);
});

test("the selected H3 task reaches both the plan and the load", () => {
  const flow = source.slice(
    source.indexOf("const loadOrStage = useCallback("),
    source.indexOf("// A GGUF pick can arrive"),
  );
  const planAt = flow.indexOf("=> getVideoDownloadPlan({");
  assert.ok(planAt >= 0, "the staged flow must request the download plan");
  const planCall = flow.slice(planAt, planAt + 1500);
  const loadCall = source.slice(
    source.indexOf("const startRequest = loadVideoModel({"),
    source.indexOf("const startRequest = loadVideoModel({") + 1500,
  );
  assert.ok(planCall.includes("h3_task: opts.h3Task"));
  assert.ok(planCall.includes("speed_mode: advanced.speed_mode"));
  assert.ok(loadCall.includes("h3_task: opts.h3Task"));
  assert.ok(source.includes('chooseH3Task("fl2va")'));
  assert.ok(source.includes('chooseH3Task("ref2va")'));
});

test("a routed H3 pipeline pick asks for the task instead of loading a default", () => {
  // A ?model= pick calls loadOrStage directly, so it needs H3 interception too.
  const routeEffect = source.slice(
    source.indexOf("const pick = diffusionRoutePick("),
    source.indexOf("const chooseH3Task = useCallback"),
  );
  assert.ok(routeEffect.length > 0, "the routed pick branch must exist");
  assert.ok(
    routeEffect.includes("isH3PipelinePick(pick.repoId, pick.opts.kind)"),
    "the routed branch must intercept an H3 pipeline pick",
  );
  const intercept = routeEffect.indexOf("isH3PipelinePick(");
  const load = routeEffect.indexOf("void loadOrStage(pick.repoId");
  assert.ok(
    intercept >= 0 && load > intercept,
    "the interception must come before the unconditional load",
  );
  assert.ok(routeEffect.includes("setPendingH3Load({"));
  assert.ok(source.includes("function isH3PipelinePick("));
  assert.ok(source.includes("isH3PipelinePick(id, spec.kind, nextFamilyOverride)"));
});

test("reapply preserves the loaded H3 task", () => {
  const reapply = source.slice(
    source.indexOf("const handleReapply = useCallback"),
    source.indexOf("const handleReapply = useCallback") + 600,
  );
  assert.ok(reapply.includes("h3Task: l.h3Task"));
});

const H3_GGUF = {
  loaded: true,
  repo_id: "/models/MiniMax-H3-GGUF",
  display_repo_id: null,
  base_repo: "MiniMaxAI/MiniMax-H3",
  model_kind: "gguf",
  gguf_filename: "minimax_h3_ref2va_pruned-Q4_K.gguf",
  h3_task: "ref2va",
  engine: "sd_cpp",
} as const;

test("Reapply takes the file the page shows, whoever loaded it", () => {
  assert.deepEqual(videoReapplyTarget(H3_GGUF), {
    repoId: H3_GGUF.repo_id, kind: "gguf", filename: H3_GGUF.gguf_filename, displayRepoId: undefined, baseRepo: undefined,
  });
  assert.equal(videoReapplyTarget({ ...H3_GGUF, loaded: false }), null);
  assert.equal(videoReapplyTarget({ ...H3_GGUF, gguf_filename: null }), null);
  assert.equal(videoReapplyTarget(null), null);
});

test("Reapply keeps the task of an H3 pipeline and a base set through the API", () => {
  const pipeline = { ...H3_GGUF, repo_id: "MiniMaxAI/MiniMax-H3", model_kind: "pipeline", gguf_filename: null, engine: "diffusers" } as const;
  assert.deepEqual(videoReapplyTarget(pipeline), {
    repoId: "MiniMaxAI/MiniMax-H3", kind: "pipeline", displayRepoId: undefined, h3Task: "ref2va",
  });
  const own = { ...H3_GGUF, engine: "diffusers", base_repo: "/models/my-wan" } as const;
  assert.equal(videoReapplyTarget(own)?.baseRepo, "/models/my-wan");
  assert.equal(videoReapplyTarget({ ...own, base_repo: own.repo_id })?.baseRepo, undefined);
  assert.equal(videoReapplyTarget({ ...own, model_kind: "single_file", gguf_filename: "a.safetensors" })?.kind, "single_file");
});

test("the Video page keeps no memory of its own of what Reapply loads", () => {
  assert.match(source, /const handleReapply = useCallback\(\(\) => \{\s*const l = videoReapplyTarget\(status\);/);
  assert.match(source, /const canReapply = videoReapplyTarget\(status\) !== null;/);
  assert.equal(source.match(/base_repo: opts\.baseRepo,/g)?.length, 2);
});
