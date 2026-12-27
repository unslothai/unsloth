// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { after, beforeEach } from "node:test";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { createContainer } from "./helpers/small-dom.ts";
import { createElement, StrictMode, useEffect } from "react";
import { createRoot } from "react-dom/client";

register("./helpers/download-lifecycle-resolver.mjs", import.meta.url);
const small = globalThis.window;
installLocalStorageFake();
// The poll loop uses window timers: run it 20 times faster.
Object.assign(globalThis.window, small, {
  setTimeout: (run: () => void, ms: number) => setTimeout(run, ms / 20),
  clearTimeout: (id: number) => clearTimeout(id),
});
Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: false });

const DIR = "../src/features/hub/download-manager";
const { useStagedDownload } = await import(`${DIR}/use-staged-download.ts`);
const { __resetDownloadManagerForTests, downloadManager, jobKeyOf, useDownloadManagerStore } =
  await import(`${DIR}/download-manager-controller.ts`);
const { clearDownloadTransportCapabilitiesCache } = await import(`${DIR}/api.ts`);
const { calls: toasts } = (await import("./helpers/toast-stub.mjs")) as {
  calls: { kind: string; title: string }[];
};

type Entry = { repoId: string; files: string[]; bytes: number };
type ServerJob = { repo: string; variant: string; files: string[]; state: string; done: number };

const MODEL = { repoId: "org/model", files: ["model.gguf"], bytes: 100 };
const DECODER = { repoId: "org/decoder", files: ["vae.safetensors"], bytes: 20 };
const ENCODER = { repoId: "org/encoder", files: ["encoder-Q4.gguf"], bytes: 50 };
const PLAN: Entry[] = [MODEL, DECODER, ENCODER];

const server = {
  jobs: new Map<string, ServerJob>(),
  log: [] as string[],
  limited: false,
  refuse: "",
};
const jobOf = (entry: Entry) => server.jobs.get(entry.repoId) as ServerJob;
const active = () => [...server.jobs.values()].filter((job) => job.state === "running" || job.state === "cancelling");
const started = () => server.log.filter((line) => line.startsWith("start"));
const key = (entry: Entry) => jobKeyOf("model", entry.repoId, "@diffusion");

function answer(path: string, query: URLSearchParams, body: Record<string, unknown>) {
  const repo = String(body.repo_id ?? query.get("repo_id"));
  const job = server.jobs.get(repo);
  switch (path) {
    case "/api/studio/download-transport-capabilities":
      return {
        http: { available: true, reason: null },
        xet: { available: true, reason: null },
        auto_resolves_to: "xet",
        speed_limited: server.limited,
      };
    case "/api/hub/download": {
      if (server.refuse === repo) throw new Error("refused");
      const files = body.files as string[];
      server.log.push(`start ${repo} ${files}`);
      server.jobs.set(repo, { repo, variant: `@${body.scope_id}`, files, state: "running", done: 0 });
      return { job_key: repo, state: "running", accepted: true };
    }
    case "/api/hub/download/cancel":
      server.log.push(`cancel ${repo}`);
      if (job) job.state = "cancelling";
      return { job_key: repo, state: "cancelling" };
    case "/api/hub/download-status":
      return { state: job?.state ?? "idle", error: job?.state === "error" ? "broken" : null };
    case "/api/hub/active-downloads":
      return {
        downloads: active()
          .filter((one) => one.repo === repo)
          .map((one) => ({ ...one, repo_id: one.repo, transport: "xet" })),
      };
    case "/api/hub/transport-status":
      return { has_partial: false, last_transport: null, resumable: true };
    case "/api/hub/gguf-download-progress": {
      const total = Number(query.get("expected_bytes"));
      const done = job?.done ?? 0;
      return { downloaded_bytes: done, completed_bytes: done, expected_bytes: total, progress: done / total };
    }
    default:
      return {};
  }
}

globalThis.fetch = (async (input: string, init?: RequestInit) => {
  await new Promise((resolve) => setTimeout(resolve, 2));
  const url = new URL(String(input), "http://studio");
  try {
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    return Response.json(answer(url.pathname, url.searchParams, body));
  } catch (error) {
    return Response.json({ detail: String(error) }, { status: 500 });
  }
}) as typeof fetch;

async function until(what: string, check: () => boolean) {
  for (let i = 0; i < 400; i += 1) {
    if (check()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  assert.fail(`never happened: ${what}\n${server.log.join("\n")}`);
}
const settle = () => new Promise((resolve) => setTimeout(resolve, 150));

function mountPage(next?: Entry[]) {
  const events: string[] = [];
  const bytes: number[] = [];
  const page = { stage: (() => 0) as (entries: Entry[]) => number, events, bytes, unmount: () => {} };
  let queued = next;
  function Page() {
    const { stage, progress } = useStagedDownload({
      scopeId: "diffusion",
      onReady: () => events.push("ready"),
      onCancelled: () => {
        events.push("stopped");
        // The Images page starts its next queued plan here.
        if (queued) stage(queued);
        queued = undefined;
      },
    });
    useEffect(() => {
      page.stage = stage;
      if (progress) bytes.push(progress.downloadedBytes);
    });
    return null;
  }
  const root = createRoot(createContainer() as unknown as Element);
  root.render(createElement(StrictMode, null, createElement(Page)));
  page.unmount = () => root.unmount();
  return page;
}

let page: ReturnType<typeof mountPage>;
async function open(next?: Entry[]) {
  page = mountPage(next);
  await settle();
  return page;
}

const close = () => {
  page?.unmount();
  __resetDownloadManagerForTests();
};
after(close);
beforeEach(() => {
  close();
  clearDownloadTransportCapabilitiesCache();
  server.jobs.clear();
  server.log = [];
  server.limited = false;
  server.refuse = "";
  toasts.length = 0;
});

test("StrictMode starts every file once, and the sum of the bytes only grows", async () => {
  const { stage, events, bytes } = await open();
  stage(PLAN);
  await until("three downloads", () => active().length === 3);
  for (const entry of PLAN) jobOf(entry).done = entry.bytes / 2;
  await until("half of the bytes", () => bytes.at(-1) === 85);
  for (const entry of [DECODER, ENCODER, MODEL]) {
    assert.deepEqual(events, []);
    jobOf(entry).done = entry.bytes;
    jobOf(entry).state = "complete";
    await until("the file to finish", () => useDownloadManagerStore.getState().jobs[key(entry)]?.state === "complete");
    await settle();
  }
  assert.deepEqual(events, ["ready"]);
  assert.equal(started().length, 3);
  assert.deepEqual(bytes, [...bytes].sort((a, b) => a - b));
});

test("a plan that follows a cancelled one waits for a shared file to stop, then loads it", async () => {
  const other = { repoId: "org/other-model", files: ["other.gguf"], bytes: 10 };
  const { stage, events } = await open([other, ENCODER]);
  stage(PLAN);
  await until("three downloads", () => active().length === 3);
  await settle();
  void downloadManager.cancel(key(MODEL));
  jobOf(MODEL).state = "cancelled";
  await until("the next plan", () => jobOf(other)?.state === "running");
  await until("the others to be cancelled", () => jobOf(ENCODER).state === "cancelling");
  await settle();
  assert.deepEqual(events, ["stopped"]);
  jobOf(ENCODER).state = "cancelled";
  await until("the shared file again", () => jobOf(ENCODER).state === "running");
  jobOf(other).state = "complete";
  jobOf(ENCODER).state = "complete";
  await until("the next plan to finish", () => events.length > 1);
  assert.deepEqual(events, ["stopped", "ready"]);
});

test("a second pick waits when the first one still loads another file of its repo", async () => {
  const { stage, events } = await open();
  stage([MODEL, ENCODER]);
  await until("two downloads", () => active().length === 2);
  const encoder8 = { ...ENCODER, files: ["encoder-Q8.gguf"] };
  const other = { repoId: "org/other-model", files: ["other.gguf"], bytes: 10 };
  stage([encoder8, other]);
  await until("the other model", () => jobOf(other)?.state === "running");
  jobOf(MODEL).state = "complete";
  await settle();
  assert.deepEqual(events, []);
  assert.deepEqual(toasts.filter(({ kind }) => kind === "info"), []);
  jobOf(ENCODER).state = "complete";
  await until("the second encoder", () => jobOf(ENCODER).files[0] === "encoder-Q8.gguf");
  jobOf(ENCODER).state = "complete";
  jobOf(other).state = "complete";
  await until("the plan to finish", () => events.length > 0);
  assert.deepEqual(events, ["ready"]);
});

test("a cancel stops what this page started, also after a second pick, and no other download", async () => {
  void downloadManager.requestStart({
    kind: "model",
    repoId: DECODER.repoId,
    variant: "@diffusion",
    scopeId: "diffusion",
    files: DECODER.files,
    expectedBytes: DECODER.bytes,
  });
  await until("the earlier download", () => active().length === 1);
  await settle();
  const { stage, events } = await open();
  stage(PLAN);
  await until("three downloads", () => active().length === 3);
  await settle();
  stage([...PLAN]);
  await settle();
  assert.equal(started().length, 3);
  void downloadManager.cancel(key(MODEL));
  await until("the cancel", () => jobOf(MODEL).state === "cancelling");
  jobOf(MODEL).state = "cancelled";
  await until("the plan to stop", () => events.length > 0);
  await settle();
  assert.deepEqual(server.log.slice(3), ["cancel org/model", "cancel org/encoder"]);
});

test("a speed limit that is set between two plans or during one holds", async () => {
  const { stage, events } = await open();
  stage([MODEL, DECODER]);
  await until("two downloads", () => active().length === 2);
  server.limited = true;
  clearDownloadTransportCapabilitiesCache();
  for (const entry of [MODEL, DECODER]) jobOf(entry).state = "complete";
  await until("the first plan to finish", () => events.length === 1);
  stage([ENCODER, { ...MODEL, repoId: "org/second" }]);
  await until("one download", () => active().length === 1);
  await settle();
  assert.equal(active().length, 1);

  jobOf(ENCODER).state = "complete";
  await until("the next file", () => server.jobs.get("org/second")?.state === "running");
});

test("a refused start ends the plan once, and the other files go on", async () => {
  server.refuse = ENCODER.repoId;
  const { stage, events } = await open();
  stage(PLAN);
  await until("the plan to stop", () => events.length > 0);
  await settle();
  assert.deepEqual(events, ["stopped"]);
  assert.deepEqual(active().map(({ repo }) => repo), [MODEL.repoId, DECODER.repoId]);
  // The panel row shows the error, so no toast repeats it.
  assert.deepEqual(toasts.filter(({ kind }) => kind !== "dismiss"), []);
});
