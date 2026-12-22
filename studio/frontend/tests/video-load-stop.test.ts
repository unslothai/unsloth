// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A load that was stopped can hold its memory for a few seconds: the page says so on the button and, for the next
// load, on its toast.

import assert from "node:assert/strict";
import test from "node:test";

import { isLoadInFlightPhase, WAITING_FOR_PREVIOUS_LOAD } from "../src/lib/swap-save-phase.ts";
import { withBackgroundLoadNotice, type LoadPhase } from "../src/lib/model-lifecycle-events.ts";
import { readSrc } from "./helpers/kit.ts";

test("waiting for the previous load is a load in flight", () => {
  assert.equal(isLoadInFlightPhase(WAITING_FOR_PREVIOUS_LOAD), true);
  assert.equal(isLoadInFlightPhase("ready"), false);
});

test("the Video page names both waits", () => {
  const page = readSrc("features/video/video-page.tsx");
  assert.match(page, /p\.phase === WAITING_FOR_PREVIOUS_LOAD\) \{\s*return \{\s*title: "Waiting for the previous load to stop…"/);
  assert.match(page, /stoppingLoad && busy === "unloading"/);
  // A page opened during the wait resumes tracking that load.
  assert.match(page, /p\.phase === "finalizing" \|\| p\.phase === WAITING_FOR_PREVIOUS_LOAD\) \{\s*setBusy\("loading"\)/);
});

test("the app keeps following a load that waits for the previous one", async () => {
  const phases: LoadPhase[] = ["waiting_for_previous_load", "waiting_for_previous_load", "finalizing", "ready"];
  let reads = 0;
  await withBackgroundLoadNotice("video", "m", async () => null, async () => phases[reads++] ?? "ready", { pollMs: 1 });
  const end = Date.now() + 2000;
  while (reads < phases.length && Date.now() < end) await new Promise((resolve) => setTimeout(resolve, 5));
  assert.equal(reads, phases.length);
});
