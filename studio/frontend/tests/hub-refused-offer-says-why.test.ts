// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
const jsx = await import("react/jsx-runtime");

const FAST = { kind: "fast_fp8", repoId: "org/model", loadKind: "pipeline", note: "8 bits." };
const FULL = { kind: "full", precision: "none", repoId: "org/model", loadKind: "pipeline", note: "16 bits." };
const REASON = "Not enough system RAM to load this model";
const RUNS = { entries: [{ repo_id: "org/model", files: ["a"], bytes: 5 }], total_bytes: 5, required_bytes: 5 };

interface Window {
  plan: { incompatible_reason?: string };
  offers: { picked: string; planOf: (offer: object) => Promise<{ plan: { incompatible_reason?: string } }> };
}

/** Download on the card of the Hub: the window it opens, or what it says instead. */
async function click(refusedKinds: string[], filename?: string) {
  const said: { window?: Window; error?: string } = {};
  const { useRequiredAssetsDownload: card } = loadWithStubs<{
    useRequiredAssetsDownload: (of: object) => { request: (fallback: () => void) => Promise<void> };
  }>(new URL("../src/features/hub/catalog/use-required-assets-download.tsx", import.meta.url), {
    "react/jsx-runtime": jsx,
    react: {
      useCallback: (run: unknown) => run,
      useEffect: () => undefined,
      useRef: (current: unknown) => ({ current }),
      useState: (init: unknown) => [
        init,
        (next: Window | null) => {
          if (next?.offers) said.window = next;
        },
      ],
    },
    "@/features/audio/api": {},
    "../../images/lib/engine-choice": { engineModelKey: () => "", engineRequestField: () => undefined, readEngineChoices: () => ({}) },
    "@/features/media-catalog": {
      useDownloadOffers: () => async (_: object, plan: (offer: object) => Promise<object>) => ({
        offers: [FAST, FULL],
        picked: "fast_fp8",
        planOf: async (offer: object) => ({ ...(await plan(offer)), offer }),
      }),
    },
    "@/lib/diffusion-pipeline-load-target": { diffusionStagingEntries: (entries: unknown) => entries },
    "@/lib/diffusion-route-pick": { diffusionFileKind: () => (filename ? "single_file" : "pipeline") },
    "@/lib/full-install-prompt": { saysPyTorchIsMissing: () => false },
    "@/lib/multi-model-refusal": { LoadRequestError: class extends Error {} },
    "@/lib/toast": { toast: { error: (_: string, more: { description: string }) => (said.error = more.description) } },
    "../stores/inventory-events": { useInventoryVersion: () => 1 },
    "../stores/hf-token-store": { useHfTokenStore: () => "" },
    "../lib/media-download-plan": {
      inFlightMediaDownloadPlan: async (_: string, body: { transformer_quant?: string }) =>
        refusedKinds.includes(body.transformer_quant ? "full" : "fast_fp8")
          ? { ...RUNS, incompatible_reason: REASON }
          : RUNS,
    },
    "../download-manager/required-assets": { additionalAssetDownloads: () => [], selectDownloadEntries: () => [] },
    "../download-manager/required-assets-dialog": { RequiredAssetsDownloadDialog: () => null },
    "../download-manager/use-hub-download-queue": { enqueueHubDownload: () => undefined },
  });
  const hub = card({ repoId: "org/model", runtime: "video", filename });
  await hub.request(() => assert.fail("the whole repository"));
  return said;
}

test("the row of a build this PC cannot load keeps its size and its reason", async () => {
  const { window, error } = await click(["full"]);
  assert.equal(error, undefined);
  assert.equal(window?.offers.picked, "fast_fp8");
  const full = await window!.offers.planOf(FULL);
  assert.deepEqual(full.plan, { ...RUNS, incompatible_reason: REASON });
});

test("the window opens on the first build that loads", async () => {
  const { window } = await click(["fast_fp8"]);
  assert.equal(window?.offers.picked, "full");
  assert.equal(window?.plan.incompatible_reason, undefined);
});

test("nothing is downloaded when no build loads, or the picked file does not", async () => {
  assert.deepEqual(await click(["fast_fp8", "full"]), { error: REASON });
  assert.deepEqual(await click(["fast_fp8"], "model.safetensors"), { error: REASON });
});
