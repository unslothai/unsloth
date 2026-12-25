// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { CONNECTION_WORKFLOWS, WORKFLOW_TABS, offeredWorkflows } from "../src/features/images/workflows.ts";
import { readSrc } from "./helpers/kit.ts";

const PAGE = readSrc("features/images/images-page.tsx");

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

// The page is one component, so this part of its layout is read from source.
test("a provider's Edit shows no size of its own", () => {
  assert.match(PAGE, /!unifiedEditActive && !\(cloud && workflow === "edit"\) && \(\s*<PanelGroup[\s\S]{0,200}\{sizeControls\}/);
});
