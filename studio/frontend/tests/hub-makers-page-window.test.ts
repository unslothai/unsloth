// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { type DownloadOffer, type OfferPick, offersOfPick } from "../src/features/media-catalog/download-offers.ts";
import {
  additionalAssetDownloads,
  selectDownloadEntries,
} from "../src/features/hub/download-manager/required-assets.ts";
import { VIDEO_CATALOG, loadSpecFor } from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { diffusionStagingEntries } from "../src/lib/diffusion-pipeline-load-target.ts";
import { diffusionFileKind } from "../src/lib/diffusion-route-pick.ts";
import { normalizeMediaOffers } from "../src/lib/media-offers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);

const REPO = "Lightricks/LTX-2.5";
const FILE = loadSpecFor(REPO, VIDEO_CATALOG)?.filename as string;
const GGUF = "distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf";
const mediaOffers = normalizeMediaOffers([
  { offers: ["gguf", "full"], models: ["lightricks/ltx-2.5", "unsloth/ltx-2.5-gguf"], needs_card: false },
]);

type Body = { model_path: string; gguf_filename?: string; model_kind?: string };
type Pending = { offers: { offers: DownloadOffer[]; picked: string } | null; offer?: DownloadOffer; entries: { repoId: string }[] };

/** Presses Download on the Hub card of `REPO`. `here`: the maker's file and all it needs are on this PC. */
async function press({ filename, loadedFile, here = false, refused = false, listed = true }: { filename?: string; loadedFile?: string; here?: boolean; refused?: boolean; listed?: boolean }) {
  const asked: Body[] = [];
  const queued: unknown[] = [];
  const said: string[] = [];
  let pending: Pending | null = null;
  let whole = 0;
  let states = 0;
  const answer = async (_page: string, body: Body) => {
    asked.push(body);
    const own = body.model_path === REPO;
    const bytes = own ? 40e9 : 16e9;
    const entry = { repo_id: body.model_path, files: [body.gguf_filename ?? "x"], bytes, gguf_filename: body.gguf_filename ?? null, checkpoint: true };
    return own && here
      ? { entries: [], total_bytes: 0, required_bytes: bytes, incompatible_reason: refused ? "Not enough system RAM" : undefined }
      : { entries: [entry], total_bytes: bytes, required_bytes: bytes };
  };
  const { useRequiredAssetsDownload: cardDownload } = loadWithStubs<{
    useRequiredAssetsDownload: (of: object) => { request: (fallback: () => void) => Promise<void> };
  }>(new URL("../src/features/hub/catalog/use-required-assets-download.tsx", import.meta.url), {
    "react/jsx-runtime": { jsx: () => null },
    react: {
      useCallback: (f: unknown) => f,
      useEffect: () => undefined,
      useRef: (current: unknown) => ({ current }),
      // checking, then the window
      useState: (init: unknown) => [init, states++ === 1 ? (next: Pending) => { pending = next; } : () => undefined],
    },
    "@/features/audio/api": {},
    "../../images/lib/engine-choice": { readEngineChoices: () => ({}), engineModelKey: () => "", engineRequestField: () => undefined },
    "@/features/media-catalog": {
      useDownloadOffers: () => async (pick: OfferPick, plan: (offer: DownloadOffer) => Promise<object>) => {
        const found = listed ? offersOfPick(pick, VIDEO_CATALOG, { hostClass: "accelerated", mediaOffers }) : null;
        const ready = (offer: DownloadOffer) => (offer.kind === "gguf" ? { ...offer, filename: GGUF } : offer);
        return found && { ...found, planOf: async (offer: DownloadOffer) => ({ ...(await plan(ready(offer))), offer: ready(offer) }) };
      },
    },
    "@/lib/diffusion-pipeline-load-target": { diffusionStagingEntries },
    "@/lib/diffusion-route-pick": { diffusionFileKind },
    "@/lib/full-install-prompt": { saysPyTorchIsMissing: () => false },
    "@/lib/multi-model-refusal": { LoadRequestError: class extends Error {} },
    "@/lib/toast": { toast: { success: (text: string) => said.push(text), error: (text: string) => said.push(text) } },
    "../stores/inventory-events": { useInventoryVersion: () => 0 },
    "../stores/hf-token-store": { useHfTokenStore: () => "" },
    "../lib/media-download-plan": { inFlightMediaDownloadPlan: answer },
    "../download-manager/required-assets": { additionalAssetDownloads, selectDownloadEntries },
    "../download-manager/required-assets-dialog": {},
    "../download-manager/use-hub-download-queue": { enqueueHubDownload: (entries: unknown) => queued.push(entries) },
  });
  const card = cardDownload({ repoId: REPO, filename, loadedFile, runtime: "video" });
  pending = null;
  await card.request(() => whole++);
  return { asked, queued, said, whole, pending: pending as Pending | null };
}

test("Download on the maker's page of a one-file model opens the window with the builds for this PC", async () => {
  const { pending, queued, whole } = await press({ loadedFile: FILE });
  assert.deepEqual([queued.length, whole], [0, 0]);
  assert.deepEqual(pending?.offers?.offers.map((o) => [o.kind, o.repoId, o.filename]), [
    ["gguf", "unsloth/LTX-2.5-GGUF", undefined],
    ["full", REPO, FILE],
  ]);
  assert.deepEqual([pending?.offers?.picked, pending?.offer?.filename], ["gguf", GGUF]);
  assert.deepEqual(pending?.entries.map((e) => e.repoId), ["unsloth/LTX-2.5-GGUF"]);
});

test("a maker's file that is on this PC with all it needs is not offered again", async () => {
  const { pending, queued, said, whole } = await press({ loadedFile: FILE, here: true });
  assert.deepEqual([pending, queued.length, whole, said], [null, 0, 0, ["Nothing left to download"]]);
});

test("a maker's file that is here but cannot run on this PC still offers the build that can", async () => {
  const { pending, said } = await press({ loadedFile: FILE, here: true, refused: true });
  assert.deepEqual([pending?.offers?.picked, pending?.offer?.filename, said], ["gguf", GGUF, []]);
});

test("without builds for this PC the file that Studio loads is fetched, not the repository", async () => {
  const { asked, queued, whole } = await press({ loadedFile: FILE, listed: false });
  assert.deepEqual([...new Set(asked.map((b) => b.gguf_filename))], [FILE]);
  assert.deepEqual([queued.length, whole], [1, 0]);
});

test("a file that was picked is fetched as picked", async () => {
  const { pending, queued } = await press({ filename: FILE });
  assert.deepEqual([pending, queued.length], [null, 1]);
});
