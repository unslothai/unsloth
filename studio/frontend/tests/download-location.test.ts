// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Download to (#10872): a model download carries the chosen folder, and nothing when none is chosen.

import assert from "node:assert/strict";
import test, { after } from "node:test";
import { register } from "node:module";
import { installLocalStorageFake } from "./helpers/kit.ts";

register("./helpers/download-lifecycle-resolver.mjs", import.meta.url);

const { storage } = installLocalStorageFake();
const originalFetch = globalThis.fetch;
after(() => {
  globalThis.fetch = originalFetch;
});

const bodies: Record<string, unknown>[] = [];
const paths: string[] = [];
globalThis.fetch = (async (input: string, init?: RequestInit) => {
  paths.push(input);
  if (init?.body) bodies.push(JSON.parse(String(init.body)));
  return new Response(JSON.stringify({ job_key: "k", state: "running" }), {
    status: 202,
    headers: { "Content-Type": "application/json" },
  });
}) as typeof fetch;

const { apiStart, apiTransportStatusWithRetry } =
  await import("../src/features/hub/download-manager/download-api-adapter.ts");
const { DOWNLOAD_DIR_STORAGE_KEY } =
  await import("../src/features/hub/download-manager/download-location.ts");

const model = {
  kind: "model" as const,
  repoId: "Org/Model-GGUF",
  variant: "Q4_K_M",
  expectedBytes: 0,
};

test("no folder chosen sends the same body as before", async () => {
  storage.removeItem(DOWNLOAD_DIR_STORAGE_KEY);
  bodies.length = 0;
  await apiStart(model, false, null);
  assert.equal(bodies.length, 1);
  assert.equal("download_dir" in bodies[0], false);
});

test("a chosen folder rides on the model download", async () => {
  storage.setItem(DOWNLOAD_DIR_STORAGE_KEY, "/mnt/e/AI/Models");
  bodies.length = 0;
  await apiStart(model, false, null);
  assert.equal(bodies[0].download_dir, "/mnt/e/AI/Models");
});

test("datasets never carry the folder", async () => {
  storage.setItem(DOWNLOAD_DIR_STORAGE_KEY, "/mnt/e/AI/Models");
  bodies.length = 0;
  await apiStart(
    { ...model, kind: "dataset" as const, variant: null },
    false,
    null,
  );
  assert.equal("download_dir" in bodies[0], false);
});

test("a folder pinned on the request wins over a later choice", async () => {
  storage.setItem(DOWNLOAD_DIR_STORAGE_KEY, "/mnt/b/Models");
  bodies.length = 0;
  await apiStart({ ...model, downloadDir: "/mnt/a/Models" }, false, null);
  await apiStart({ ...model, downloadDir: null }, false, null);
  assert.equal(bodies[0].download_dir, "/mnt/a/Models");
  assert.equal("download_dir" in bodies[1], false);
});

test("Resume after a cancel keeps the folder; a failed start takes the new choice", async () => {
  const { withDownloadDir } =
    await import("../src/features/hub/download-manager/transport-conflict.ts");
  const { putJob, jobKeyOf } =
    await import("../src/features/hub/download-manager/download-manager-state.ts");
  storage.setItem(DOWNLOAD_DIR_STORAGE_KEY, "/mnt/b/Models");
  const base = {
    key: jobKeyOf("model", model.repoId, model.variant),
    kind: "model" as const,
    repoId: model.repoId,
    variant: model.variant,
    downloadedBytes: 0,
    completedBytes: 0,
    completeOnDisk: false,
    expectedBytes: 0,
    fraction: 0,
    bytesPerSec: 0,
    etaSeconds: 0,
    error: null,
    startedAt: 1,
    downloadDir: "/mnt/a/Models",
  };
  putJob({ ...base, state: "cancelled" });
  assert.equal(withDownloadDir(model).downloadDir, "/mnt/a/Models");
  putJob({
    ...base,
    state: "error",
    error: "The parent folder does not exist.",
  });
  assert.equal(withDownloadDir(model).downloadDir, "/mnt/b/Models");
});


test("a GGUF update and its preflight keep the selected copy on retry", async () => {
  const { withDownloadDir } =
    await import("../src/features/hub/download-manager/transport-conflict.ts");
  const { retryRequestFor } =
    await import("../src/features/hub/download-manager/retry-download.ts");
  const updateCachePath = "cache:installed-copy";
  storage.setItem(DOWNLOAD_DIR_STORAGE_KEY, "/mnt/other/Models");
  bodies.length = 0;

  const retry = withDownloadDir(
    retryRequestFor({ ...model, state: "error", updateCachePath }),
  );
  assert.equal(retry.downloadDir, undefined);
  await apiTransportStatusWithRetry(retry);
  const preflight = new URL(paths.at(-1) ?? "", "http://localhost");
  assert.equal(preflight.searchParams.get("update_cache_path"), updateCachePath);

  await apiStart(retry, false, null);
  assert.equal(bodies[0].update_cache_path, updateCachePath);
  assert.equal("download_dir" in bodies[0], false);
});

test("Resume from the card after a cancelled GGUF update keeps the selected copy", async () => {
  const { withDownloadDir } =
    await import("../src/features/hub/download-manager/transport-conflict.ts");
  const { putJob, jobKeyOf } =
    await import("../src/features/hub/download-manager/download-manager-state.ts");
  storage.setItem(DOWNLOAD_DIR_STORAGE_KEY, "/mnt/other/Models");
  const updateCachePath = "cache:installed-copy";
  putJob({
    key: jobKeyOf("model", model.repoId, model.variant),
    kind: "model",
    repoId: model.repoId,
    variant: model.variant,
    downloadedBytes: 0,
    completedBytes: 0,
    completeOnDisk: false,
    expectedBytes: 0,
    fraction: 0,
    bytesPerSec: 0,
    etaSeconds: 0,
    error: null,
    startedAt: 1,
    state: "cancelled",
    updateCachePath,
  });
  const resumed = withDownloadDir(model);
  assert.equal(resumed.updateCachePath, updateCachePath);
  assert.equal(resumed.downloadDir, undefined);
  bodies.length = 0;
  await apiStart(resumed, false, null);
  assert.equal(bodies[0].update_cache_path, updateCachePath);
  assert.equal("download_dir" in bodies[0], false);
});

test("Resume after a cancelled GGUF update's row expired keeps the selected copy", async () => {
  const { withDownloadDir } =
    await import("../src/features/hub/download-manager/transport-conflict.ts");
  const { finalize } = await import("../src/features/hub/download-manager/poll-loop.ts");
  const { putJob, jobKeyOf, getState, removeJob, discardDeletedModelInventoryHints } =
    await import("../src/features/hub/download-manager/download-manager-state.ts");
  storage.setItem(DOWNLOAD_DIR_STORAGE_KEY, "/mnt/other/Models");
  const updateCachePath = "cache:expired-row";
  const key = jobKeyOf("model", model.repoId, model.variant);
  putJob({
    key,
    kind: "model",
    repoId: model.repoId,
    variant: model.variant,
    downloadedBytes: 0,
    completedBytes: 0,
    completeOnDisk: false,
    expectedBytes: 0,
    fraction: 0,
    bytesPerSec: 0,
    etaSeconds: 0,
    error: null,
    startedAt: 1,
    state: "running",
    updateCachePath,
  });
  const win = globalThis.window as unknown as Record<string, unknown>;
  const saved = { setTimeout: win.setTimeout, clearTimeout: win.clearTimeout };
  Object.assign(win, { setTimeout: () => 0, clearTimeout: () => {} });
  try {
    finalize(key, "cancelled");
    removeJob(key);
  } finally {
    Object.assign(win, saved);
  }
  assert.equal(getState().jobs[key], undefined);
  assert.equal(withDownloadDir(model).updateCachePath, updateCachePath);
  assert.equal(withDownloadDir(model).updateCachePath, updateCachePath);
  discardDeletedModelInventoryHints(model.repoId, model.variant);
  assert.equal(withDownloadDir(model).updateCachePath, undefined);
  assert.equal(withDownloadDir(model).downloadDir, "/mnt/other/Models");
});

test("Resume from the card after a failed GGUF update keeps the selected copy", async () => {
  const { withDownloadDir } =
    await import("../src/features/hub/download-manager/transport-conflict.ts");
  const { putJob, jobKeyOf, removeJob, discardDeletedModelInventoryHints } =
    await import("../src/features/hub/download-manager/download-manager-state.ts");
  storage.setItem(DOWNLOAD_DIR_STORAGE_KEY, "/mnt/other/Models");
  const key = jobKeyOf("model", model.repoId, model.variant);
  putJob({
    key,
    kind: "model",
    repoId: model.repoId,
    variant: model.variant,
    downloadedBytes: 0,
    completedBytes: 0,
    completeOnDisk: false,
    expectedBytes: 0,
    fraction: 0,
    bytesPerSec: 0,
    etaSeconds: 0,
    error: "network",
    startedAt: 1,
    state: "error",
    updateCachePath: "cache:failed-update",
  });
  assert.equal(withDownloadDir(model).updateCachePath, "cache:failed-update");
  discardDeletedModelInventoryHints(model.repoId);
  assert.equal(withDownloadDir(model).updateCachePath, undefined);
  const win = globalThis.window as unknown as Record<string, unknown>;
  const saved = { clearTimeout: win.clearTimeout };
  Object.assign(win, { clearTimeout: () => {} });
  try {
    removeJob(key);
  } finally {
    Object.assign(win, saved);
  }
});

test("a plan is asked with the chosen folder, which is added when it is new", async () => {
  const { requestPlan } = await import("../src/lib/download-folder.ts");
  const sent: [string, unknown][] = [];
  const server = (added: number, entries: object[] = []) => {
    let known = false;
    return async (url: string, init: RequestInit) => {
      const { download_dir } = JSON.parse(String(init.body)) as { download_dir: string };
      sent.push([url, download_dir]);
      if (url === "/api/hub/download-folder") {
        known = added === 200;
        return new Response("{}", { status: added });
      }
      return download_dir === "" || known
        ? new Response(JSON.stringify({ entries }), { status: 200 })
        : new Response("{}", { status: 400, headers: { "X-Unsloth-Refusal": "unknown-download-folder" } });
    };
  };
  const ask = async (send: ReturnType<typeof server>) => {
    sent.length = 0;
    return (await requestPlan(send, "/plan", { model_path: "Org/Model" })).status;
  };
  storage.removeItem(DOWNLOAD_DIR_STORAGE_KEY);
  assert.equal(await ask(server(200)), 200);
  assert.deepEqual(sent, [["/plan", ""]]);
  storage.setItem(DOWNLOAD_DIR_STORAGE_KEY, "/mnt/usb");
  const send = server(200);
  assert.equal(await ask(send), 200);
  assert.deepEqual(sent, [["/plan", "/mnt/usb"], ["/api/hub/download-folder", "/mnt/usb"], ["/plan", "/mnt/usb"]]);
  await ask(send);
  assert.deepEqual(sent, [["/plan", "/mnt/usb"]]);
  // The folder cannot be used: a model that is complete still loads, a download does not go elsewhere.
  assert.equal(await ask(server(400)), 200);
  assert.equal(await ask(server(400, [{}])), 400);
  storage.removeItem(DOWNLOAD_DIR_STORAGE_KEY);
});

test("the files of a plan go to the folder it names", async () => {
  const { diffusionStagingEntries } = await import("../src/lib/diffusion-pipeline-load-target.ts");
  const staged = (folder: { download_dir?: string | null }) =>
    diffusionStagingEntries(
      [{ repo_id: "Org/Model", files: ["a"], bytes: 1, gguf_filename: null, ...folder }],
      "Org/Model",
      {},
    )[0];
  assert.equal(staged({ download_dir: "/mnt/usb" }).downloadDir, "/mnt/usb");
  // The Models folder lacks less: null pins it, whatever is chosen when the download starts.
  assert.equal(staged({ download_dir: null }).downloadDir, null);
  // An older backend does not say: the choice at the start of the download counts, as before.
  assert.equal("downloadDir" in staged({}), false);
});
