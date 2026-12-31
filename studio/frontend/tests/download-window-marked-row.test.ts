// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { offersOfPick } from "../src/features/media-catalog/download-offers.ts";
import { IMAGE_CATALOG, VIDEO_CATALOG } from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import type { HostClass } from "../src/features/model-picker/components/model-selector/host-artifact-policy.ts";
import { normalizeMediaOffers } from "../src/lib/media-offers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { useOfferPlans } = loadWithStubs<{ useOfferPlans: (request: object, known: object) => { kind: string | null; plan: object | null } }>(
  new URL("../src/features/media-catalog/offer-plans.ts", import.meta.url),
  { react: React, "../hub/download-manager/required-assets": {}, "./refused-build": { refused: () => false, refusalOf: () => null }, "../images/lib/engine-choice": { pickedEngine: () => undefined, nativeLeads: () => false } },
);

function marked(repoId: string, offers: string[], needs_card: boolean, hostClass: HostClass = needs_card ? "cpu-only" : "gguf-only") {
  const mediaOffers = normalizeMediaOffers([{ offers, needs_card, models: [repoId] }]);
  const found = offersOfPick({ repoId }, [...IMAGE_CATALOG, ...VIDEO_CATALOG], { hostClass, mediaOffers });
  const known = { plan: { entries: [], total_bytes: 0 }, entries: [{ bytes: 1 }] };
  let seen: ReturnType<typeof useOfferPlans> | undefined;
  const Window = () => {
    seen = useOfferPlans({ ...found, planOf: async () => known }, known);
    return null;
  };
  renderToStaticMarkup(React.createElement(Window));
  return [seen?.kind, Boolean(seen?.plan)];
}

test("the window opens with the server's first build marked, also on a PC without a graphics card", () => {
  for (const needsCard of [true, false]) {
    for (const id of ["Lightricks/LTX-2.5", "Lightricks/LTX-2.3", "MiniMaxAI/MiniMax-H3"])
      assert.deepEqual(marked(id, ["gguf"], needsCard), ["gguf", true], id);
    assert.deepEqual(marked("Wan-AI/Wan2.2-TI2V-5B-Diffusers", ["gguf", "full"], needsCard), ["gguf", true]);
    assert.deepEqual(marked("Lightricks/LTX-2", ["full"], needsCard), ["full", true]);
  }
});

test("files that Studio cannot run on this PC are not marked", () => {
  const nf4 = "ideogram-ai/ideogram-4-nf4";
  assert.deepEqual(marked(`${nf4}-diffusers`, ["full"], false, "cpu-only"), [null, false]);
  assert.deepEqual(marked(`${nf4}-diffusers`, ["full"], false, "dense-quant"), ["own", true]);
  assert.deepEqual(marked(nf4, ["full"], false, "cpu-only"), ["own", true]);
});
