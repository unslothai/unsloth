// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Chat's picture window names a refusal as the Model hub does. Only a check that failed "can't confirm".

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { type StubElement, loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
const planRefusals = await import("../src/lib/plan-refusal.ts");
const { LoadRequestError } = await import("../src/lib/multi-model-refusal.ts");
const { saysPyTorchIsMissing } = await import("../src/lib/full-install-prompt.ts");
const { canChooseImageEncoder, diffusionStagingEntries, isInt8EncoderUpgrade, needsOnlyAssets } = await import("../src/lib/diffusion-pipeline-load-target.ts");
const { offersInstead, refusalOf } = await import("../src/features/media-catalog/refused-build.ts");

const ui = new Proxy({}, { get: (_, name) => name });
const named = (...names: string[]) => Object.fromEntries(names.map((name) => [name, () => undefined]));

const { ImageDownloadConsentDialog } = loadWithStubs<{ ImageDownloadConsentDialog: (props: object) => StubElement }>(
  new URL("../src/components/image-download-consent-dialog.tsx", import.meta.url),
  {
    "react/jsx-runtime": stubJsxRuntime(),
    react: { useState: (init: unknown) => [init, () => undefined], useId: () => "id" },
    "@/components/ui/button": ui,
    "@/components/ui/dialog": ui,
    "@/features/hub": { assetLabel: () => "", formatDownloadBytes: String, sharedFilesNote: () => null },
    "@/features/media-catalog": { planSize: () => "", useOfferPlans: () => ({}) },
    "@/features/media-catalog/catalog-store": { currentMediaCatalog: () => ({}) },
    "@/features/media-catalog/starter-choice": { licenseNoteFor: () => null },
    "@/lib/diffusion-pipeline-load-target": { canChooseImageEncoder, isInt8EncoderUpgrade, needsOnlyAssets },
    "@/lib/full-install-prompt": { saysPyTorchIsMissing, upgradeAction: () => undefined },
    "@/lib/plan-refusal": planRefusals,
    "./download-offers": {},
  },
);

/** The text of each element called `type`, with function components rendered. */
function textOf(node: unknown, type: string, inside = false): string {
  if (Array.isArray(node)) return node.map((child) => textOf(child, type, inside)).join("");
  if (typeof node === "string") return inside ? node : "";
  if (!node || typeof node !== "object") return "";
  const element = node as StubElement;
  if (typeof element.type === "function") return textOf(element.type(element.props), type, inside);
  return textOf(element.props.children, type, inside || element.type === type);
}

/** Picks a picture model in Chat on a server with this answer to the plan request. */
async function pick(answer: object | Error, filename?: string) {
  const pending = { repoId: "org/model", name: "Model", kind: filename ? "gguf" : "pipeline", filename };
  const states: unknown[] = [];
  let effects: (() => unknown)[] = [];
  let slot = 0;
  const { CreateImageDownloads } = loadWithStubs<{ CreateImageDownloads: () => StubElement | null }>(
    new URL("../src/features/chat/create-image-download-dialog.tsx", import.meta.url),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      react: {
        useEffect: (run: () => unknown) => effects.push(run),
        useRef: (current: unknown) => ({ current }),
        useState: (init: unknown) => {
          const at = slot++;
          if (!(at in states)) states[at] = init;
          return [states[at], (next: unknown) => (states[at] = next)];
        },
      },
      "@/components/image-download-consent-dialog": { ImageDownloadConsentDialog },
      "@/components/ui/button": ui,
      "@hugeicons/core-free-icons": ui,
      "@hugeicons/react": ui,
      "@/features/hub/download-manager": { useStagedDownload: () => ({ stage: () => undefined }) },
      "@/features/hub/stores/hf-token-store": { getHfToken: () => "", hfApiToken: () => undefined },
      "@/features/images/api": {
        getDiffusionDownloadPlan: async () => {
          if (answer instanceof Error) throw answer;
          return answer;
        },
      },
      "../images/lib/engine-choice": { ...named("engineModelKey", "engineRequestField"), readEngineChoices: () => ({}) },
      "@/features/media-catalog": { offersInstead, refusalOf, useDownloadOffers: () => async () => null },
      "@/lib/diffusion-pipeline-load-target": { canChooseImageEncoder, diffusionStagingEntries, needsOnlyAssets },
      "./components/model-load-status": {},
      "@/lib/local-path": { looksLikeLocalPath: () => false },
      "@/lib/media-load-toast": { createMediaLoadToast: () => named("setCancel") },
      "@/lib/plan-refusal": planRefusals,
      "@/lib/toast": {},
      "@/lib/use-diffusion-pick-toast": { useDiffusionPickToast: () => named("show", "dismiss", "take") },
      "@tanstack/react-router": { useNavigate: () => undefined },
      "./create-image-mode": {},
      "./create-image-ready": {},
      "./stores/chat-runtime-store": {},
      "./stores/create-image-store": {
        useCreateImageConfirmStore: (read: (s: object) => unknown) => read({ pending, setPending: () => undefined }),
      },
    },
  );
  CreateImageDownloads();
  for (const run of effects) run();
  await new Promise((done) => setTimeout(done, 0));
  slot = 0;
  effects = [];
  const shown = CreateImageDownloads();
  assert.ok(shown, "the window is open");
  return [textOf(shown, "DialogTitle"), textOf(shown, "DialogDescription")];
}

const plan = { entries: [], total_bytes: 0 };
const CARD = "org/model needs at least 6.1 GiB of VRAM, this card has 6.0 GiB.";
const BUSY = "This model needs about 40 GB of free RAM, and 20 GB is available. Close other applications and try again.";
const TORCH = "This model needs PyTorch, which this install does not have. Pick a GGUF version, or upgrade to the full install.";
const WHOLE = "Unsloth cannot run ERNIE-Image from a GGUF or a single file. Pick org/model instead.";

test("a refused picture model says in the title why it is refused", async () => {
  for (const [reason, title] of [
    [CARD, "This model cannot run on this PC"],
    [BUSY, "Not enough free memory for this model"],
    [TORCH, "This model needs PyTorch"],
  ]) {
    assert.deepEqual(await pick({ ...plan, incompatible_reason: reason }), [title, reason]);
    // The same refusal as an HTTP error, which the server sends when it refuses before the plan.
    assert.deepEqual(await pick(new LoadRequestError(reason, 409, {})), [title, reason]);
  }
});

test("a refused file is not blamed on the model", async () => {
  const file = "model-Q4_K_M.gguf";
  const onThisPc = "This file cannot run on this PC";
  assert.deepEqual(await pick({ ...plan, incompatible_reason: CARD }, file), [onThisPc, CARD]);
  assert.deepEqual(await pick({ ...plan, incompatible_reason: CARD, incompatible_code: "no-engine-package" }), [onThisPc, CARD]);
  assert.deepEqual(await pick(new LoadRequestError(WHOLE, 400, {}), file), ["This file cannot run in Unsloth", WHOLE]);
});

test("a check that failed keeps its title", async () => {
  const title = "Can't confirm this download";
  assert.deepEqual(await pick(new LoadRequestError("Bad gateway", 502, {})), [title, "Couldn't check the download. Bad gateway"]);
  assert.deepEqual(await pick({ ...plan, plan_failed: true }), [
    title,
    "Some required files could not be checked. Try again before downloading.",
  ]);
  // Some files could not be listed, and the model is refused all the same.
  assert.deepEqual(await pick({ ...plan, plan_failed: true, incompatible_reason: CARD }), ["This model cannot run on this PC", CARD]);
});

/** What the Edit bar says under the first model it offers. */
async function offered(answer: object | Error) {
  const states: unknown[] = [];
  let slot = 0;
  const effects: (() => unknown)[] = [];
  const { EditModelOffers } = loadWithStubs<{ EditModelOffers: (props: object) => StubElement }>(
    new URL("../src/features/images/edit-bar/edit-offer.tsx", import.meta.url),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      react: {
        useEffect: (run: () => unknown) => effects.push(run),
        useMemo: (make: () => unknown) => make(),
        useRef: (current: unknown) => ({ current }),
        useState: (init: unknown) => {
          const at = slot++;
          if (!(at in states)) states[at] = init;
          return [states[at], (next: unknown) => (states[at] = typeof next === "function" ? next(states[at]) : next)];
        },
      },
      "@hugeicons/core-free-icons": ui,
      "@hugeicons/react": ui,
      "@/components/ui/button": ui,
      "@/components/ui/dropdown-menu": ui,
      "@/components/ui/info-hint": ui,
      "@/features/hub/download-manager": { formatDownloadBytes: String },
      "@/features/hub/stores/hf-token-store": { getHfToken: () => "", hfApiToken: () => undefined },
      "@/features/media-catalog/use-media-catalog": { currentMediaCatalog: () => ({}), useImageCatalog: () => [] },
      "@/features/media-catalog/use-starter-cards": {
        useStarterCards: () => [{ entry: { id: "m", workflow: "edit" }, option: { id: "org/model", meta: {} } }],
      },
      "@/features/model-picker/components/model-selector/model-catalog": { loadSpecFor: () => null },
      "@/hooks/use-host-class": { useHostClass: () => "" },
      "@/i18n": { useT: () => (key: string) => key },
      "@/lib/loaded-media-name": { mediaModelName: () => ({ name: "Model" }) },
      "@/lib/diffusion-pipeline-load-target": { diffusionStagingEntries },
      "@/lib/plan-refusal": planRefusals,
      "../api": {
        getDiffusionDownloadPlan: async () => {
          if (answer instanceof Error) throw answer;
          return answer;
        },
      },
      "../examples/fox-watercolor.webp": {},
      "../examples/fox.webp": {},
      "../lib/model-note": {},
      "./edit-download": { plannedBody: (body: object) => body },
      "./edit-offer.css": {},
    },
  );
  const shown = () => {
    slot = 0;
    return textOf(EditModelOffers({ title: "Title", models: [], onGet: () => undefined }), "p");
  };
  shown();
  for (const run of effects) run();
  await new Promise((done) => setTimeout(done, 0));
  return shown().replace("Title", "");
}

test("the Edit bar gives the reason of a refusal, and blames the connection only for a failed check", async () => {
  assert.equal(await offered({ ...plan, incompatible_reason: CARD }), CARD);
  assert.equal(await offered(new LoadRequestError(CARD, 409, {})), CARD);
  assert.equal(await offered({ ...plan, plan_failed: true, incompatible_reason: CARD }), CARD);
  const failed = "imageEdit.sizeUnknown";
  assert.equal(await offered({ ...plan, plan_failed: true }), failed);
  assert.equal(await offered(new LoadRequestError("Bad gateway", 502, {})), failed);
  assert.equal(await offered(new Error("Failed to fetch")), failed);
});
