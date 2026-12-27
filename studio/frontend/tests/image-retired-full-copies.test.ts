// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  isRetiredCopySnapshot,
  matchesRememberedModel,
  readImageModel,
  redirectRetiredImagePick,
  rememberImageModel,
  retiredSnapshotAsLoaded,
} from "../src/features/images/image-model-recall.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

installLocalStorageFake();

test("a pipeline pick of a retired FLUX.3 full copy loads the base it copies", () => {
  assert.deepEqual(redirectRetiredImagePick({ repoId: "unsloth/flux-3-image-klein", kind: "pipeline" }), {
    repoId: "black-forest-labs/flux-3-image-klein",
    kind: "pipeline",
  });
  assert.equal(
    redirectRetiredImagePick({ repoId: "Unsloth/FLUX-3-Image-Klein-Base", kind: "pipeline" as const }).repoId,
    "black-forest-labs/flux-3-image-klein-base",
  );
});

test("its root bf16 transformer is the pipeline load; other picks stay as named", () => {
  assert.deepEqual(
    redirectRetiredImagePick({
      repoId: "unsloth/flux-3-image-klein",
      kind: "single_file" as const,
      filename: "model.safetensors",
    }),
    { repoId: "black-forest-labs/flux-3-image-klein", kind: "pipeline" },
  );
  // Supplied encoder or VAE files make it another build, which stays on the copy.
  const withVae = {
    repoId: "unsloth/flux-3-image-klein",
    kind: "single_file" as const,
    filename: "model.safetensors",
    vaeFile: "x/vae.safetensors",
  };
  assert.equal(redirectRetiredImagePick(withVae), withVae);
  const withEncoder = { ...withVae, vaeFile: undefined, textEncoderFiles: ["x/te.safetensors"] };
  assert.equal(redirectRetiredImagePick(withEncoder), withEncoder);
  const other = { repoId: "unsloth/flux-3-image-klein-FP8", kind: "pipeline" as const };
  assert.equal(redirectRetiredImagePick(other), other);
});

test("a downloaded snapshot of a retired copy loads from disk, not through its base", () => {
  // Redirecting a downloaded copy would need the base's mirror, which may not be cached offline.
  const downloaded = {
    repoId: "/hf/hub/models--unsloth--flux-3-image-klein-base/snapshots/abc",
    kind: "pipeline" as const,
    displayRepoId: "unsloth/flux-3-image-klein-base",
  };
  assert.equal(redirectRetiredImagePick(downloaded), downloaded);
  const rootTransformer = {
    repoId: "/hf/hub/models--unsloth--flux-3-image-klein/snapshots/abc",
    kind: "single_file" as const,
    filename: "model.safetensors",
    displayRepoId: "unsloth/flux-3-image-klein",
  };
  assert.equal(redirectRetiredImagePick(rootTransformer), rootTransformer);
});

test("a remembered retired copy is recalled as itself: the backend decides whether it loads from disk", () => {
  rememberImageModel({ repoId: "unsloth/flux-3-image-klein", kind: "pipeline" });
  const recalled = readImageModel();
  assert.deepEqual(recalled, { repoId: "unsloth/flux-3-image-klein", kind: "pipeline" });
  const base = { loaded: true, repo_id: "black-forest-labs/flux-3-image-klein", model_kind: "pipeline" };
  assert.deepEqual(retiredSnapshotAsLoaded(recalled!, base), { repoId: "black-forest-labs/flux-3-image-klein", kind: "pipeline" });
  const own = { loaded: true, repo_id: "unsloth/flux-3-image-klein", model_kind: "pipeline" };
  assert.equal(retiredSnapshotAsLoaded(recalled!, own), recalled);
});

test("a model remembered as the copy's snapshot path is recalled as that snapshot", () => {
  const snapshot = "/home/me/.cache/huggingface/hub/models--unsloth--flux-3-image-klein/snapshots/0123abc";
  rememberImageModel({ repoId: snapshot, kind: "pipeline" });
  assert.deepEqual(readImageModel(), { repoId: snapshot, kind: "pipeline" });
  const mirror = {
    repoId: "/home/me/.cache/huggingface/hub/models--unsloth--flux-3-image-klein-FP8/snapshots/0123abc",
    kind: "pipeline" as const,
  };
  assert.equal(redirectRetiredImagePick(mirror), mirror);
});

test("a retired copy's snapshot is planned before it loads, since only the backend knows it is complete", () => {
  // A direct load of an incomplete snapshot would pull the base's mirror outside the download plan.
  const snapshot = "/hf/hub/models--unsloth--flux-3-image-klein/snapshots/abc";
  assert.equal(isRetiredCopySnapshot({ repoId: snapshot, displayRepoId: "unsloth/flux-3-image-klein" }), true);
  assert.equal(isRetiredCopySnapshot({ repoId: snapshot }), true);
  assert.equal(isRetiredCopySnapshot({ repoId: "/models/klein", displayRepoId: "unsloth/flux-3-image-klein-base" }), true);
  assert.equal(isRetiredCopySnapshot({ repoId: "unsloth/flux-3-image-klein" }), true);
  assert.equal(
    isRetiredCopySnapshot({ repoId: "/hf/hub/models--unsloth--flux-3-image-klein-FP8/snapshots/abc" }),
    false,
  );
  assert.equal(isRetiredCopySnapshot({ repoId: "/models/other", displayRepoId: "unsloth/flux-3-image-klein-FP8" }), false);

  const page = readSrc("features/images/images-page.tsx");
  const body = page.slice(page.indexOf("const loadOrStage = useCallback("), page.indexOf("const loadOrStageRef"));
  assert.match(body, /const retiredSnapshot = isRetiredCopySnapshot\(\{ repoId, displayRepoId: opts\.displayRepoId \}\);\s*if \(retiredSnapshot\) source = "hub";/);
  assert.match(body, /requestDownloadPlan\(repoId, opts, advanced, opts\.displayRepoId\)/);
  assert.match(body, /retiredSnapshot\s*\? diffusionStagingEntries\(plan\.entries, repoId, \{ filename: opts\.filename \}\)/);
  assert.ok(body.indexOf("if (retiredSnapshot) source") < body.indexOf('if (source !== "hub" && !downloadOnly)'));
  // Redirecting before the backend sees the pick would send a complete copy as the base's id.
  assert.doesNotMatch(page, /redirectRetiredImagePick\(/);
});

test("a retired copy's snapshot that loaded through its base is remembered as that base", () => {
  const snapshot = "/hf/hub/models--unsloth--flux-3-image-klein/snapshots/abc";
  const base = { loaded: true, repo_id: "black-forest-labs/flux-3-image-klein", model_kind: "pipeline" };
  const pipeline = { repoId: snapshot, kind: "pipeline" as const, displayRepoId: "unsloth/flux-3-image-klein" };
  const resolved = retiredSnapshotAsLoaded(pipeline, base);
  assert.deepEqual(resolved, { repoId: "black-forest-labs/flux-3-image-klein", kind: "pipeline" });
  assert.equal(matchesRememberedModel(resolved, base), true);
  const rootTransformer = { repoId: snapshot, kind: "single_file" as const, filename: "model.safetensors", baseRepo: snapshot };
  assert.deepEqual(retiredSnapshotAsLoaded(rootTransformer, base), {
    repoId: "black-forest-labs/flux-3-image-klein",
    kind: "pipeline",
  });
  const asItself = { loaded: true, repo_id: snapshot, model_kind: "pipeline" };
  assert.equal(retiredSnapshotAsLoaded(pipeline, asItself), pipeline);
  const other = { loaded: true, repo_id: "black-forest-labs/flux-3-image-klein-base", model_kind: "pipeline" };
  assert.equal(retiredSnapshotAsLoaded(pipeline, other), pipeline);
  assert.deepEqual(retiredSnapshotAsLoaded(rootTransformer, asItself), {
    repoId: snapshot,
    kind: "pipeline",
  });
  const unrelated = { repoId: "/models/sdxl", kind: "pipeline" as const };
  assert.equal(retiredSnapshotAsLoaded(unrelated, base), unrelated);

  const page = readSrc("features/images/images-page.tsx");
  const ready = page.slice(page.indexOf('toast.success("Model loaded"'));
  const reconcile = ready.indexOf("lastLoad.current = finished ? retiredSnapshotAsLoaded(finished, loaded) : finished");
  assert.ok(reconcile > 0 && reconcile < ready.indexOf("rememberFinishedLoad(lastLoad.current, loaded"));
});
