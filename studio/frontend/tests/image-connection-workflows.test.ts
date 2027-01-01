// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { generateGate } from "../src/features/images/lib/generate-gate.ts";
import {
  CONNECTION_WORKFLOWS,
  WORKFLOW_TABS,
  missingToolNotice,
  offeredWorkflows,
  toolNeedsNative,
} from "../src/features/images/workflows.ts";

test("a connection offers Create and Edit, and no other image workflow", () => {
  assert.deepEqual([...CONNECTION_WORKFLOWS], ["create", "edit"]);
  const off = WORKFLOW_TABS.map((tab) => tab.id).filter((id) => !CONNECTION_WORKFLOWS.includes(id));
  assert.deepEqual(off, ["transform", "inpaint", "extend", "upscale", "reference"]);
});

test("the tabs follow the run target: a provider, another computer, the loaded model, or none yet", () => {
  const loaded = ["txt2img", "inpaint", "outpaint"];
  assert.deepEqual(offeredWorkflows({ workflows: null }, loaded), ["create", "edit"]);
  assert.deepEqual(offeredWorkflows({ workflows: ["txt2img", "upscale"] }, loaded), ["create", "upscale"]);
  assert.deepEqual(offeredWorkflows(null, loaded), ["create", "inpaint", "extend"]);
  assert.equal(offeredWorkflows(null, null), null);
});

test("a tool the model lacks holds Generate and Queue and says why, but not while busy", () => {
  assert.equal(missingToolNotice("upscale", ["create", "upscale"]), null);
  const toolProblem = missingToolNotice("upscale", ["create", "edit"]);
  assert.equal(toolProblem, "Upscale needs another model");
  const gate = (busy: string | null) =>
    generateGate({
      busy,
      presetsHydrated: true,
      loaded: true,
      canRecallModel: false,
      external: false,
      switching: false,
      loraReload: "reload",
      queueWaiting: true,
      canQueue: true,
      toolProblem,
    });
  assert.deepEqual(gate(null), { disabled: true, action: "generate", label: "Generate", notice: toolProblem });
  assert.equal(gate("loading").notice, null);
});

test("a tool available on the native engine says to switch and detects native-only workflows", () => {
  assert.equal(missingToolNotice("inpaint", ["create", "edit", "reference"], ["inpaint"]), "Inpaint needs the native engine. Switch?");
  assert.equal(missingToolNotice("inpaint", ["create", "edit", "reference"], ["upscale"]), "Inpaint needs another model");
  assert.equal(missingToolNotice("inpaint", ["create", "inpaint"], ["inpaint"]), null);

  const redraws = ["img2img", "upscale", "inpaint", "outpaint"];
  for (const id of ["transform", "upscale", "inpaint", "extend"] as const) {
    assert.equal(toolNeedsNative(redraws, id), true);
  }
  for (const id of ["create", "edit", "reference"] as const) {
    assert.equal(toolNeedsNative(redraws, id), false);
  }
  assert.equal(toolNeedsNative([], "inpaint"), false);
  assert.equal(toolNeedsNative(undefined, "inpaint"), false);
});
