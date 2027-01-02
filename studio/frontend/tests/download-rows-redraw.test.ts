// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

register("./helpers/download-lifecycle-resolver.mjs", import.meta.url);
installLocalStorageFake();

const { getState, patchJob, putJob, useDownloadManagerStore } =
  await import("../src/features/hub/download-manager/download-manager-state.ts");
type Job = Parameters<typeof putJob>[0];

test("a poll that changes nothing leaves the downloads as they are", () => {
  for (const key of ["a", "b"]) {
    putJob({ key, kind: "model", repoId: `unsloth/${key}`, variant: "Q4_K_M", state: "running", downloadedBytes: 1, error: null, startedAt: 1 } as Job);
  }
  let told = 0;
  const stop = useDownloadManagerStore.subscribe(() => (told += 1));
  const { jobs } = getState();
  patchJob("a", { downloadedBytes: 1, error: null });
  patchJob("a", {});
  patchJob("gone", { downloadedBytes: 5 });
  assert.equal(getState().jobs, jobs);
  assert.equal(told, 0);

  patchJob("a", { downloadedBytes: 2, error: null });
  assert.equal(told, 1);
  assert.equal(getState().jobs.a.downloadedBytes, 2);
  assert.equal(getState().jobs.b, jobs.b);

  patchJob("a", { state: "complete" });
  const done = getState();
  assert.ok(done.jobs.a.completedAt);
  assert.match(done.completedHintSignature, /unsloth\/a/);
  patchJob("a", { state: "complete" });
  assert.equal(getState(), done);
  stop();
});

test("a download row is drawn for its own job, not for each other one", () => {
  assert.match(
    readSrc("features/hub/download-manager/download-manager-panel.tsx"),
    /const DownloadRow = memo\(function DownloadRow\(/,
  );
});
