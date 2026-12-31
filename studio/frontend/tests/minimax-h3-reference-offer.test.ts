// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const leading = await import("../src/features/model-picker/components/model-selector/leading-gguf.ts");
const presentation = await import("../src/features/model-picker/components/model-selector/variant-presentation.ts");

const H3 = "unsloth/MiniMax-H3-GGUF";
type Files = [quant: string, filename: string, mib: number][];
// The server marks one file for each task (_mark_task_defaults).
const TASK_DEFAULTS = ["minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf", "minimax_h3_ref2va_pruned-Q3_K.gguf"];
const { default: defaultVariant, files }: { default: string; files: Files } = JSON.parse(
  readFileSync(new URL("./fixtures/media-gguf-files.json", import.meta.url), "utf-8"),
)[H3];

type Offer = { kind: string; repoId: string; filename?: string };
type Hook = {
  useDownloadOffers: (scope: string) => (
    pick: Offer,
    plan: (offer: Offer) => Promise<unknown>,
    h3Task?: string,
  ) => Promise<{ planOf: (offer: Offer) => Promise<{ offer: Offer }> }>;
};

function offeredFile(names: Files, gpuGb: number, h3Task?: string): Promise<string | undefined> {
  const variants = names.map(([quant, filename, mib]) => ({
    quant,
    filename,
    size_bytes: mib * 1024 ** 2,
    task_default: TASK_DEFAULTS.includes(filename),
  }));
  const { useDownloadOffers: offersHook } = loadWithStubs<Hook>(
    new URL("../src/features/media-catalog/use-download-offers.ts", import.meta.url),
    {
      react: { useCallback: (fn: unknown) => fn, useEffect: (run: () => void) => run(), useRef: (current: unknown) => ({ current }) },
      "../hub/inventory/api": { listGgufVariants: async () => ({ variants, default_variant: defaultVariant }) },
      "../hub/stores/hf-token-store": { getHfToken: () => null, hfApiToken: () => undefined },
      "@/features/model-picker": { ggufQuantLabel: (name: string) => name },
      "../model-picker/components/model-selector/leading-gguf": leading,
      "../model-picker/components/model-selector/variant-presentation": presentation,
      "@/hooks/use-host-class": { useMediaHost: () => ({ hostClass: "cuda", mediaOffers: {} }) },
      "@/hooks/use-system": { measuredSystemInfo: async () => null },
      "./catalog-store": { currentMediaCatalog: () => ({ video: [] }) },
      "./download-offers": { offersOfPick: () => ({ offers: [], picked: "fast_fp8" }) },
      "../images/lib/engine-choice": { leadingEnginePlan: () => null, pickedEngine: () => null },
      "./use-media-gguf-host": {
        useMediaGgufHost: () => () => ({ gpuGb, systemRamGb: 12, hostPooledMemory: false, budgetKnown: true, isMac: false }),
      },
    },
  );
  const gguf = { kind: "gguf", repoId: H3 };
  return offersHook("video")({ kind: "pipeline", repoId: "MiniMaxAI/MiniMax-H3" }, async () => ({}), h3Task)
    .then((offers) => offers.planOf(gguf))
    .then(({ offer }) => offer.filename);
}

test("the GGUF offered for Reference to video takes references, on every card", async () => {
  for (const gpuGb of [6, 8, 12, 16, 24]) {
    assert.equal(await offeredFile(files, gpuGb, "ref2va"), TASK_DEFAULTS[1], `${gpuGb} GB`);
    assert.equal(await offeredFile(files, gpuGb, "fl2va"), TASK_DEFAULTS[0], `${gpuGb} GB`);
    assert.equal(await offeredFile(files, gpuGb), TASK_DEFAULTS[0], `${gpuGb} GB, no task named`);
  }
});

test("a repository without a file for the task offers none", async () => {
  const textOnly = files.filter(([, name]) => name.includes("fl2va"));
  await assert.rejects(offeredFile(textOnly, 12, "ref2va"), /lists no GGUF file/);
});

test("the Video page asks for the offers of the chosen mode, or of the mode of the chosen file", () => {
  const page = readSrc("features/video/video-page.tsx");
  assert.match(page, /const h3Task = opts\.h3Task \?\? h3TaskOfFile\(opts\.filename\);/);
  const asked = page.slice(page.indexOf("const buildsOf = "), page.indexOf("await requestConsent({"));
  assert.match(asked, /const target = \{ kind: offer\.loadKind, filename: offer\.filename, h3Task \};/);
  assert.match(asked, /\},\s+h3Task,\s+\);/);
  assert.equal(presentation.h3TaskOfFile("x/minimax_h3_ref2va_pruned-Q4_K.gguf"), "ref2va");
  assert.equal(presentation.h3TaskOfFile("minimax_h3_fl2va_pruned-Q4_K.gguf"), "fl2va");
  assert.equal(presentation.h3TaskOfFile("minimax_h3_image_pruned-Q4_K_M.gguf"), undefined);
  assert.equal(presentation.h3TaskOfFile(undefined), undefined);
});
