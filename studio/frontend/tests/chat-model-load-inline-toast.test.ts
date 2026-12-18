// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Loads started from chat show progress in the composer instead of a toast. The load decisions sit
// inside a React hook whose awaits span the backend load, so these are source contracts.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

const runtime = readFileSync(
  fileURLToPath(
    new URL("../src/features/chat/hooks/use-chat-model-runtime.ts", import.meta.url),
  ),
  "utf8",
);
const chatPage = readFileSync(
  fileURLToPath(new URL("../src/features/chat/chat-page.tsx", import.meta.url)),
  "utf8",
);
const apiMonitor = readFileSync(
  fileURLToPath(
    new URL("../src/features/api-monitor/api-monitor-page.tsx", import.meta.url),
  ),
  "utf8",
);

test("chat loads start in inline mode, other surfaces keep the toast", () => {
  assert.match(chatPage, /useChatModelRuntime\(\{\s*inlineLoadStatus: true\s*\}\)/);
  assert.match(runtime, /setLoadToastDismissedState\(inlineLoadStatus\)/);
  assert.match(runtime, /inlineLoadStatus \?\? false/);
  assert.match(apiMonitor, /useChatModelRuntime\(\)/);
  assert.doesNotMatch(apiMonitor, /useChatModelRuntime\(\{\s*inlineLoadStatus/);
});

test("the progress toast is not created for an inline load", () => {
  assert.match(
    runtime,
    /const toastId = loadToastDismissedRef\.current\s*\?\s*null\s*:\s*toast\(/,
  );
  assert.match(runtime, /loadToastIdRef\.current = toastId;/);
});

test("waiting for an engine choice updates the inline status instead of the toast", () => {
  const from = runtime.indexOf("Nothing loads until the dialog is answered");
  assert.notEqual(from, -1);
  const section = runtime.slice(from, runtime.indexOf("const engine = await confirmManagedEngineIfNeeded", from));
  assert.match(section, /setLoadProgress\(\{[\s\S]*?Choose how to run/);
  assert.match(section, /percent: null/);
  assert.match(section, /phase: "starting"/);
  assert.match(section, /Waiting for an engine/);
});

test("no progress update can mint a second toast", () => {
  // Deleting one if/else guard would let a 2s poll create a fresh toast each tick
  // in inline mode, where toastId is null and sonner assigns a new id per call.
  assert.equal(runtime.match(/if \(loadToastDismissedRef\.current\) \{/g)?.length, 10);
  assert.equal(runtime.match(/id: toastId \?\? undefined/g)?.length, 11);
  assert.match(runtime, /if \(engine && !loadToastDismissedRef\.current\)/);
});

test("a finished inline load still announces itself with a toast", () => {
  assert.match(runtime, /dismissLoadFailureToasts\(\);\s*if \(loadToastDismissedRef\.current\) \{\s*showLoadedToast/);
  assert.match(runtime, /if \(loadToastDismissedRef\.current\) \{\s*trackLoadFailureToast\(toast\.error\(title,/);
});

test("declining the engine picker cannot clear an immediate retry's progress", async () => {
  const { confirmManagedEngineIfNeeded, useManagedEngineOfferStore } =
    await import("../src/features/model-picker/hooks/managed-engine-offer.ts");
  const runs = await import("../src/features/chat/utils/model-load-run.ts");
  const start = runtime.indexOf("const resetLoadingUi = useCallback(");
  const end = runtime.indexOf("const renderLoadDescription", start);
  const offer = runtime.indexOf("if (engineOffer) {", runtime.indexOf("async function performLoad"));
  const chosen = runtime.indexOf("if (engine && !loadToastDismissedRef.current)", offer);
  assert.ok(start >= 0 && end > start && offer >= 0 && chosen > offer);
  const progress: (string | null)[] = [];
  const load = new Function(
    "confirmManagedEngineIfNeeded", "runs", "setLoadProgress",
    `const { ownsModelLoadRun, releaseOwnedModelLoadRun } = runs;
     const useCallback = fn => fn;
     const activeLoadRunRef = {}, loadingModelRef = {}, loadAbortRef = {}, loadToastIdRef = {};
     const cancelUnloadPendingRef = {}, loadLifecycleLeaseRef = { current: null };
     const loadToastDismissedRef = { current: true };
     const setLoadingModel = () => {};
     const setLoadToastDismissedState = value => { loadToastDismissedRef.current = value; };
     ${runtime.slice(start, end).replace("run: ActiveModelLoadRun", "run")}
     return async (attemptId, displayName) => {
       const modelId = displayName, abortCtrl = new AbortController();
       const engineOffer = { quantization: "fp8", engines: ["vllm"] };
       const loadRun = { attemptId };
       activeLoadRunRef.current = loadRun;
       setLoadToastDismissedState(true);
       try {
         ${runtime.slice(offer, chosen)}
           return engine;
         }
       } finally {
         resetLoadingUiForRun(loadRun);
       }
     };`,
  )(confirmManagedEngineIfNeeded, runs, (value: { label: string } | null) => {
    progress.push(value?.label ?? null);
  });
  const first = load(1, "first");
  useManagedEngineOfferStore.getState().resolve(null);
  const retry = load(2, "retry");
  assert.equal(await first, null);
  assert.deepEqual(progress, ["Choose how to run first.", "Choose how to run retry."]);
  assert.equal(useManagedEngineOfferStore.getState().modelName, "retry");
  useManagedEngineOfferStore.getState().resolve(null);
  assert.equal(await retry, null);
  assert.equal(progress.at(-1), null);
});
