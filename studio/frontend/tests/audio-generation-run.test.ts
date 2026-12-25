// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { GenerationJob, RunGeneration } from "../src/features/audio/hooks/use-generation-run.ts";
import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Press = Omit<GenerationJob, "failed" | "setError">;

/** The page's one runner with every host call written down in order. */
async function page({ released, showing = "speak" }: { released?: boolean; showing?: string } = {}) {
  const calls: string[] = [];
  const call = (name: string) => (value?: unknown) => void calls.push(value === undefined ? name : `${name} ${value}`);
  const host = {
    busyRef: { current: null as string | null },
    generateAbort: { current: null as AbortController | null },
    setBusy: call("busy"),
    updateGenerationPhase: call("phase"),
    setMode: call("mode"),
    setAdvancedOpen: call("advanced"),
    refreshStatus: async () => call("status")(),
    activeRef: { current: true },
    modeRef: { current: showing },
    pendingTranscribeRelease: { current: released === undefined ? null : Promise.resolve(released) },
    replayQueuedTtsPick: call("replay"),
  };
  const { useGenerationRun } = loadWithStubs<{ useGenerationRun: (host: unknown) => RunGeneration }>(
    new URL("../src/features/audio/hooks/use-generation-run.ts", import.meta.url),
    {
      react,
      "@/lib/toast": { toast: { error: call("toast") } },
      "../api": {},
      "../audio-failure-actions": { reportAudioFailure: () => null },
      "../audio-options": {
        audioOptionLabel: (name: string) => name,
        missingRequiredAudioOptions: (specs: { name: string }[], values: Record<string, unknown>) =>
          specs.filter((spec) => !(spec.name in values)),
      },
      "../audio-page-policy": {},
      "../audio-workspace-utils": {},
      "./use-audio-gallery": {},
    },
  );
  let run: RunGeneration = async () => {};
  const view = open(() => {
    run = useGenerationRun(host);
    return null;
  });
  await view.settle();
  const press = (job: Press) => run({ failed: "It failed.", setError: call("error"), ...job });
  return { calls, host, press, view };
}

const STARTED = ["busy generating", "phase preparing"];
const ENDED = ["phase null", "busy null"];

test("a run goes through its phases and frees the page before the queued pick loads", async () => {
  const { calls, host, press } = await page();
  await press({
    onStart: () => calls.push("start"),
    run: async ({ finishing }) => {
      calls.push("run");
      await press({ run: async () => void calls.push("second") });
      finishing();
    },
    onEnd: () => calls.push("end"),
  });
  assert.deepEqual(calls, [
    "busy generating", "start", "phase preparing", "phase generating", "run", "phase finishing", "end", ...ENDED, "replay",
  ]);
  assert.equal(host.busyRef.current, null);
  assert.equal(host.generateAbort.current, null);
});

test("nothing is sent when Transcribe keeps its model, a check fails or an option is missing", async () => {
  const run = async () => assert.fail("sent");
  const kept = await page({ released: false });
  await kept.press({ run });
  assert.deepEqual(kept.calls, [...STARTED, ...ENDED, "mode transcribe"]);
  const refused = await page({ released: true });
  await refused.press({ run, ready: () => false });
  assert.deepEqual(refused.calls, [...STARTED, ...ENDED]);
  const missing = await page();
  await missing.press({
    run,
    requiredOptions: { specs: [{ name: "steps" }] as never, values: {}, before: "converting" },
  });
  assert.deepEqual(missing.calls, [...STARTED, ...ENDED, "advanced true", "toast Set steps in Advanced before converting."]);
});

test("a failure says why and reads the status again; an expired upload has its own card and no toast", async () => {
  const failing = async (error: unknown, expired?: GenerationJob["expired"]) => {
    const { calls, press } = await page({ showing: "transcribe" });
    await press({ run: async () => { throw error; }, expired });
    return calls.slice(3, -2);
  };
  assert.deepEqual(await failing(new Error("Out of memory.")), ["phase finishing", "error Out of memory.", "toast Out of memory.", "status"]);
  assert.deepEqual(await failing("odd"), ["phase finishing", "error It failed.", "toast It failed.", "status"]);
  assert.deepEqual(await failing(new Error("404"), () => "Add it again."), ["phase finishing", "error Add it again.", "status"]);
});

test("Stop is silent, and only a run that may restart the server reads the status after it", async () => {
  const stopped = async (refreshAfter?: GenerationJob["refreshAfter"]) => {
    const { calls, host, press } = await page();
    await press({
      refreshAfter,
      run: async ({ signal }) => {
        host.generateAbort.current?.abort();
        signal.throwIfAborted();
      },
    });
    return calls.slice(3);
  };
  assert.deepEqual(await stopped(), [...ENDED, "replay"]);
  assert.deepEqual(await stopped(["success"]), [...ENDED, "replay"]);
  assert.deepEqual(await stopped(["success", "stop"]), ["status", ...ENDED, "replay"]);
});

test("leaving the app's page for good aborts the run", async () => {
  const { host, press, view } = await page();
  let signal: AbortSignal | undefined;
  const done = press({
    run: (tools) => {
      signal = tools.signal;
      return new Promise((resolve) => tools.signal.addEventListener("abort", () => resolve()));
    },
  });
  assert.equal(host.busyRef.current, "generating");
  view.close();
  assert.equal(signal?.aborted, true);
  await done;
});
