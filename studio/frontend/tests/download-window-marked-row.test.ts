// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { offersOfPick } from "../src/features/media-catalog/download-offers.ts";
import { VIDEO_CATALOG } from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { normalizeMediaOffers } from "../src/lib/media-offers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { useOfferPlans } = loadWithStubs<{ useOfferPlans: (request: object, known: object) => { kind: string | null; plan: object | null } }>(
  new URL("../src/features/media-catalog/offer-plans.ts", import.meta.url),
  { react: React, "../hub/download-manager/required-assets": {}, "../images/lib/engine-choice": { pickedEngine: () => undefined, nativeLeads: () => false } },
);

/** The marked row of the window for this page, as it opens. */
function marked(repoId: string, offers: string[], needs_card: boolean) {
  const mediaOffers = normalizeMediaOffers([{ offers, needs_card, models: [repoId] }]);
  const found = offersOfPick({ repoId }, VIDEO_CATALOG, { hostClass: needs_card ? "cpu-only" : "gguf-only", mediaOffers });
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
