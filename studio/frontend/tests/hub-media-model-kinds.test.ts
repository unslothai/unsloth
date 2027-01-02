// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import { hubRepoIsGguf } from "../src/features/hub/lib/model-identifiers.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
const planRefusals = await import("../src/lib/plan-refusal.ts");
const { LoadRequestError } = await import("../src/lib/multi-model-refusal.ts");

test("a gguf tag on a full diffusers model does not make it a GGUF repo", () => {
  const bnb = {
    name: "unsloth/Qwen-Image-2512-unsloth-bnb-4bit",
    library_name: "diffusers",
    tags: ["diffusers", "safetensors", "gguf", "diffusers:QwenImagePipeline"],
  };
  assert.equal(hubRepoIsGguf(bnb), false);
  assert.equal(hubRepoIsGguf({ name: "unsloth/Z-Image-GGUF", tags: ["diffusers:ZImagePipeline"] }), true);
  assert.equal(hubRepoIsGguf({ name: "someone/quants", tags: ["gguf"] }), true);
  for (const file of ["lib/view-models.ts", "hooks/use-hub-model-search.ts"])
    assert.match(readSrc(`features/hub/${file}`), /const isGguf = hubRepoIsGguf\(/);
});

test("the memory line for chat models stays off picture, video and speech models", () => {
  assert.match(
    readSrc("features/hub/catalog/model-inspector.tsx"),
    /vramInfo=\{runsOnMediaRuntime \|\| cpuRunsHere \? null : vramInfo\}/,
  );
});

type Hook = { request: (fallback: () => void) => Promise<void>; hostNote: string | null; plan: unknown };

async function askFor(reason: string | Error, answer?: object, filename?: string) {
  const states: unknown[] = [];
  const effects: (() => void)[] = [];
  const toasts: string[] = [];
  let slot = 0;
  let callback = 0;
  const callbacks: unknown[] = [];
  const { useRequiredAssetsDownload } = loadWithStubs<{ useRequiredAssetsDownload: (props: object) => Hook }>(
    new URL("../src/features/hub/catalog/use-required-assets-download.tsx", import.meta.url),
    {
      "react/jsx-runtime": { jsx: () => null, jsxs: () => null },
      react: {
        useCallback: (fn: unknown) => {
          const i = callback++;
          callbacks[i] ??= fn;
          return callbacks[i];
        },
        useEffect: (run: () => void) => effects.push(run),
        useRef: (current: unknown) => ({ current }),
        useState: (init: unknown) => {
          const i = slot++;
          if (!(i in states)) states[i] = init;
          return [states[i], (value: unknown) => { states[i] = value; }];
        },
      },
      "@/features/audio/api": {},
      "@/lib/diffusion-route-pick": { diffusionFileKind: () => undefined },
      "@/lib/plan-refusal": planRefusals,
      "@/lib/toast": { toast: { error: (text: string) => toasts.push(text) } },
      "../stores/inventory-events": { useInventoryVersion: () => 0 },
      "../stores/hf-token-store": { useHfTokenStore: () => null },
      "../lib/media-download-plan": { inFlightMediaDownloadPlan: () => (answer ? Promise.resolve(answer) : Promise.reject(reason instanceof Error ? reason : new Error(reason))) },
      "../download-manager/required-assets": {},
      "../download-manager/required-assets-dialog": {},
      "../download-manager/use-hub-download-queue": {},
      "../../images/lib/engine-choice": {},
      "@/features/media-catalog": { useDownloadOffers: () => () => null },
      "@/hooks/use-host-class": { useMediaHost: () => ({ mediaOffers: null }) },
      "@/lib/diffusion-pipeline-load-target": {},
      "@/lib/media-offers": { offersOf: () => null },
    },
  );
  const Render = () => {
    slot = 0;
    callback = 0;
    return useRequiredAssetsDownload({ repoId: "org/model", filename, runtime: "images" });
  };
  const first = Render();
  Object.assign(globalThis, { window: { setTimeout: (run: () => void) => run(), clearTimeout: () => undefined } });
  effects[0]();
  await new Promise((done) => setImmediate(done));
  let whole = 0;
  await first.request(() => whole++);
  const { hostNote, plan } = Render();
  return { hostNote, plan, whole, toasts };
}

test("a model Studio has no pipeline for says so, and Download takes its files", async () => {
  for (const reason of [
    "'unsloth/ERNIE-Image-Turbo-GGUF' is not a supported diffusion image model.",
    "'unsloth/Wan2.2-I2V-A14B-FP8' is not a supported text-to-video model.",
  ]) {
    const seen = await askFor(reason);
    assert.match(seen.hostNote ?? "", /cannot run this model yet/);
    assert.deepEqual([seen.whole, seen.toasts], [1, []]);
    assert.deepEqual(seen.plan, { entries: [], total_bytes: 0, required_bytes: 0 });
  }
});

test("a file of a family that loads only as a full repository names that repository before Download", async () => {
  const reason =
    "Unsloth cannot run Ideogram 4.6 from a GGUF or a single file. Pick the full repository instead, for example ideogram-ai/Ideogram-4.6-dev.";
  const seen = await askFor(reason);
  assert.equal(seen.hostNote, reason);
  assert.deepEqual([seen.whole, seen.toasts], [0, ["This file cannot run in Unsloth"]]);
});

test("a model that this PC cannot run is refused under that title, not as a failed check", async () => {
  const reason = "wan2.2-ti2v-5b needs at least 6.1 GiB of VRAM, this card has 6.0 GiB.";
  const plan = { entries: [], total_bytes: 0, required_bytes: 0, incompatible_reason: reason };
  const seen = await askFor("", plan);
  assert.deepEqual([seen.whole, seen.toasts], [0, ["This model cannot run on this PC"]]);
  const noEngine = await askFor("", { ...plan, incompatible_code: "no-engine-package" });
  assert.deepEqual(noEngine.toasts, ["This file cannot run on this PC"]);
  const file = await askFor("", plan, "model-Q4_K_M.gguf");
  assert.deepEqual(file.toasts, ["This file cannot run on this PC"]);
});

test("a refusal that can pass, or that only the install causes, is not blamed on the PC", async () => {
  const plan = { entries: [], total_bytes: 0, required_bytes: 0 };
  const memory = "MiniMax-H3 GGUF needs about 40 GB of free RAM, and 20 GB is available. Close other applications and try again.";
  const torch = "This model needs PyTorch, which this install does not have. Pick a GGUF version, or upgrade to the full install.";
  for (const [reason, title] of [
    [memory, "Not enough free memory for this model"],
    [torch, "This model needs PyTorch"],
  ]) {
    const seen = await askFor("", { ...plan, incompatible_reason: reason });
    assert.deepEqual([seen.whole, seen.toasts], [0, [title]]);
  }
});

test("a refusal sent as an HTTP 409 has the same title, and other HTTP errors stay failed checks", async () => {
  const reason = "FP8 needs a graphics card that this PC does not have.";
  const refused = await askFor(new LoadRequestError(reason, 409, {}));
  assert.deepEqual([refused.whole, refused.toasts], [0, ["This model cannot run on this PC"]]);
  const failed = await askFor(new LoadRequestError("Bad gateway", 502, {}));
  assert.deepEqual([failed.whole, failed.toasts], [0, ["Could not check required files"]]);
});

test("a PC without a usable GPU is told so in the title, although the server sends HTTP 400", async () => {
  const reasons = [
    "This device has no GPU PyTorch can use, so Krea 2 runs only as a GGUF on the native engine (sd.cpp).",
    "This device has no GPU PyTorch can use, so ltx-2.5 loads only as a GGUF here.",
    "MiniMax-H3-Image needs an NVIDIA or AMD GPU and cannot run on the CPU yet: its 33B image model and 33B",
  ];
  for (const reason of reasons) {
    const model = await askFor(new LoadRequestError(reason, 400, {}));
    assert.deepEqual([model.whole, model.toasts], [0, ["This model cannot run on this PC"]]);
    const file = await askFor(new LoadRequestError(reason, 400, {}), undefined, "model-FP8.safetensors");
    assert.deepEqual(file.toasts, ["This file cannot run on this PC"]);
  }
  const wrong = await askFor(new LoadRequestError("A model file with this name does not exist.", 400, {}));
  assert.deepEqual(wrong.toasts, ["Could not check required files"]);
  const server = ["diffusion_engine_router", "video", "diffusion_minimax_h3_image"].map((name) =>
    readFileSync(new URL(`../../backend/core/inference/${name}.py`, import.meta.url), "utf8"),
  );
  for (const [i, reason] of reasons.entries()) assert.ok(server[i].includes(reason.slice(0, 42)), reason);
});

test("a GGUF that only needs the native engine is not called impossible on this PC", async () => {
  const lead = "This device has no GPU PyTorch can use, so GGUF image models run only on the native engine (sd.cpp).";
  const reason = `${lead} The Diffusers engine is not available for them here; choose Auto or Native (sd.cpp).`;
  const refused = new LoadRequestError(reason, 400, {});
  for (const file of [undefined, "model-Q4_K_M.gguf"]) {
    assert.deepEqual((await askFor(refused, undefined, file)).toasts, ["This model needs the native image engine"]);
  }
  const server = readFileSync(new URL("../../backend/core/inference/diffusion_engine_router.py", import.meta.url), "utf8");
  assert.ok(server.includes(lead));
});

test("any other refusal is still shown and downloads nothing", async () => {
  const seen = await askFor("Hugging Face cannot be reached");
  assert.equal(seen.hostNote, null);
  assert.deepEqual([seen.whole, seen.toasts], [0, ["Could not check required files"]]);
  assert.equal(seen.plan, null);
});

test("the search of the Video list finds the Wan 2.2 5B GGUF by its name", () => {
  const pickers = readSrc("features/model-picker/components/model-selector/pickers.tsx");
  const search = pickers.slice(pickers.indexOf("const searchIdsFrom = "), pickers.indexOf("const hfIds = "));
  assert.match(search, /curatedOfferable\(id\) \|\| Boolean\(catalog && groupForRepoId\(id, catalog\)\?\.torchFreeOnly\)/);
});

test("a repository the Hub counts no downloads for shows no number", () => {
  const inspector = readSrc("features/hub/catalog/model-inspector.tsx");
  assert.match(inspector, /\{model\.downloads !== 0 && \(\s*<StatRow\s*label="Downloads"/);
  for (const file of ["model-card.tsx", "models-catalog-rows.tsx"]) {
    assert.match(readSrc(`features/hub/catalog/${file}`), /\{row\.result\.downloads > 0 && \(\s*<StatChip\s*icon=\{Download01Icon\}/, file);
  }
  const table = readSrc("features/hub/catalog/models-table.tsx");
  assert.equal(table.match(/hidden=\{(?:row\.result\.statsUnknown \|\| )?!row\.result\.downloads\}>\s*<HugeiconsIcon\s*icon=\{Download01Icon\}/g)?.length, 2);
});
