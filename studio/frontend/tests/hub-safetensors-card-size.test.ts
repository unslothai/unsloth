// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { type DownloadOffer, offerTitle } from "../src/features/media-catalog/download-offers.ts";
import { readSrc } from "./helpers/kit.ts";
import { type StubElement, loadWithStubs } from "./helpers/module-stubs.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
const { createElement, Fragment } = await import("react");
const jsx = await import("react/jsx-runtime");
const { formatDownloadBytes, sharedFilesNote } = await import("../src/features/hub/download-manager/required-assets.ts");
const { artifactForRepoId, catalogPageFor, loadSpecFor, VIDEO_CATALOG } = await import("../src/features/model-picker/components/model-selector/model-catalog.ts");
const { formatBytes } = await import("../src/features/hub/lib/format.ts");

const REPOSITORY = 204e9;
const part = ({ children }: { children?: unknown }) => createElement(Fragment, null, children as never);
const parts = new Proxy({}, { get: () => part });
const noop = () => undefined;

type Plan = { required_bytes: number; total_bytes: number } | null | undefined;

function card(props: Record<string, unknown>, plan: Plan, offer?: Partial<DownloadOffer>, shared: object | null = null, choices?: { filename: string; bytes: number }[]) {
  const seen: { choices?: StubElement["props"]; run?: () => void; whole: number; asked?: string; picked?: string; runtime?: string } = { whole: 0 };
  let states = 0;
  const { SafetensorsDownloadCard } = loadWithStubs<{ SafetensorsDownloadCard: (props: object) => never }>(
    new URL("../src/features/hub/catalog/safetensors-download-card.tsx", import.meta.url),
    {
      "react/jsx-runtime": jsx,
      react: {
        useEffect: noop,
        useMemo: (make: () => unknown) => make(),
        // The first state is the repository listing, answered here at once.
        useState: (init: unknown) =>
          states++ === 0
            ? [{ key: `hf::${props.repoId ?? "org/model"}::`, info: { weightsBytes: REPOSITORY, totalBytes: REPOSITORY }, choices }, noop]
            : [init, noop],
      },
      "../lib/sdxl-checkpoints": parts,
      "../download-manager/required-assets": {
        formatDownloadBytes,
        sharedFilesNote,
        imageCheckpointSelection: (_repo: string, files?: object[]) => ({ active: undefined, selected: files?.[0] }),
      },
      "./media-download-choices": {
        MediaDownloadChoices: (choices: StubElement["props"]) => {
          seen.choices = choices;
          return null;
        },
      },
      "../download-manager/use-hub-download-queue": { useHubDownloadPlan: () => undefined, useHubQueue: noop },
      "../download-manager/hub-plan-progress": parts,
      "./use-required-assets-download": {
        useRequiredAssetsDownload: ({ filename, loadedFile, runtime }: { filename?: string; loadedFile?: string; runtime?: string }) => {
          seen.runtime = runtime;
          seen.asked = loadedFile;
          seen.picked = filename;
          return { plan, offer, checking: false, checkpointInstalled: false, dialog: null };
        },
      },
      "@/features/media-catalog": { offerTitle },
      "@/lib/hf-endpoint": { useHfEndpoint: () => "hf" },
      "@/components/ui/tooltip": parts,
      "../download-manager": {
        useHttpPartialsResumable: () => true,
        useRepoDownload: () => ({ progress: null, cancelling: false, repoPeerActive: false }),
      },
      "../hooks/use-online-status": { useOnlineStatus: () => true },
      "../hooks/use-shared-bytes": { useSharedBytes: (repoId: string | null) => (repoId ? shared : null) },
      "../inventory": parts,
      "@/features/model-picker/components/model-selector/model-catalog": {
        artifactForRepoId,
        groupForRepoId: (repoId: string) => (["org/packed", "Comfy-Org/MiniMax-H3", "Lightricks/LTX-2.3"].includes(repoId) ? undefined : {}),
        IMAGE_CATALOG: [],
        loadSpecFor,
        VIDEO_CATALOG,
      },
      "../stores/inventory-events": { bumpInventoryVersion: noop },
      "../lib/dataset-size": parts,
      "../lib/delete-blocker": { deleteBlocker: () => null },
      "../lib/format": { formatBytes },
      "../lib/token-fingerprint": { fingerprintToken: () => "" },
      "../stores/hf-token-store": { useHfTokenStore: () => null },
      "./dot-tag": { DotTag: ({ label }: { label: string }) => createElement("i", null, label) },
      "./download-card": {
        CardDivider: () => null,
        DeleteConfirmDialog: () => null,
        DownloadActionButton: () => createElement("button", null, "Download"),
        DownloadCard: part,
        ModelRunActionButton: ({ onClick }: { onClick: () => void }) => {
          seen.run = onClick;
          return createElement("button", null, "Run");
        },
        useConfigureIntent: noop,
      },
      "./gguf-download-card": { QuantOptionsMenu: () => null },
      "./mlx-update-action": { MlxUpdateAction: () => null, useMlxRootUpdate: () => false },
      "./use-card-delete": { useCardDelete: () => ({ deleting: false, runDelete: noop }) },
      "./delete-impact": {
        DeleteImpactSummary: () => null,
        deleteConfirmGate: () => ({}),
        listedDependents: () => [],
        useDeleteImpact: noop,
      },
      "./use-download-card-state": {
        isRepoDownloadProgress: () => false,
        useDownloadCardState: () => ({ starting: false, disabled: false, onClick: () => seen.whole++ }),
      },
    },
  );
  const Card = () =>
    SafetensorsDownloadCard({
      repoId: "org/model",
      isDownloaded: false,
      isActive: false,
      isLoadingThisModel: false,
      ...props,
    });
  const text = renderToStaticMarkup(createElement(Card)).replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
  return { text, seen };
}

test("a picture model's card shows what Download fetches, and offers the whole repository beside it", () => {
  const { text, seen } = card({ assetRuntime: "images" }, { required_bytes: 49.8e9, total_bytes: 49.8e9 });
  assert.equal(text, "Safetensors 49.8 GB Download");
  const { needed, repository } = seen.choices as Record<string, { bytes: number; start: () => void }>;
  assert.deepEqual([needed.bytes, repository.bytes], [49.8e9, REPOSITORY]);
  repository.start();
  assert.equal(seen.whole, 1);
});

test("the card shows the best build for this PC, and the 16-bit files are a choice of its window", () => {
  const offer = { kind: "gguf", title: "GGUF", quant: "Q4_K_M", repoId: "org/model-GGUF" } as const;
  const { text, seen } = card({ assetRuntime: "images" }, { required_bytes: 11.2e9, total_bytes: 11.2e9 }, offer);
  assert.equal(text, "GGUF (Q4_K_M) 11.2 GB Download");
  const { needed, readDense, repository } = seen.choices as Record<string, { bytes: number }>;
  assert.deepEqual([needed, readDense, repository.bytes], [null, null, REPOSITORY]);
  let ran: unknown;
  const here = card({ assetRuntime: "images", onRunPlanned: (of: unknown) => { ran = of; } }, { required_bytes: 11.2e9, total_bytes: 0 }, offer);
  here.seen.run?.();
  assert.equal(ran, offer);
});

test("files that are already here are taken off the size", () => {
  assert.match(card({ assetRuntime: "video" }, { required_bytes: 53.2e9, total_bytes: 5.2e9 }).text, / 5\.2 GB /);
});

test("no wrong size is shown while the plan is asked for", () => {
  const { text, seen } = card({ assetRuntime: "images" }, undefined);
  assert.equal(text, "Safetensors Download");
  assert.equal(seen.choices, undefined);
});

test("without a plan the size is not known, and the whole repository is still offered", () => {
  const { text, seen } = card({ assetRuntime: "images" }, null);
  assert.equal(text, "Safetensors Size not known Download");
  const { needed, readDense, repository } = seen.choices as Record<string, { bytes: number; start: () => void }>;
  assert.deepEqual([needed, readDense, repository.bytes], [null, null, REPOSITORY]);
  repository.start();
  assert.equal(seen.whole, 1);
});

test("a model with nothing left to download runs, also when the inventory does not list it", () => {
  let ran = 0;
  const onRunPlanned = () => ran++;
  const complete = card({ assetRuntime: "images", onRunPlanned }, { required_bytes: 17.3e9, total_bytes: 0 });
  assert.equal(complete.text, "On device Safetensors 17.3 GB Run");
  complete.seen.run?.();
  assert.equal(ran, 1);
  const missing = card({ assetRuntime: "images", onRunPlanned }, { required_bytes: 17.3e9, total_bytes: 9e9 });
  assert.equal(missing.text, "Safetensors 9.0 GB Download");
  assert.equal(missing.seen.run, undefined);
  assert.match(card({ assetRuntime: "images", onRunPlanned }, null).text, /Size not known Download$/);
  assert.match(
    readSrc("features/hub/catalog/model-inspector.tsx"),
    /routableToMediaPage\(model\.kind, model\.localSource\)\s*\? \(offer\?: DownloadOffer\) =>\s*onRun\(/,
  );
});

test("a model with nothing left to download has no Download button", () => {
  const { text } = card({ assetRuntime: "images" }, { required_bytes: 49.8e9, total_bytes: 0 });
  assert.equal(text, "On device Safetensors 49.8 GB");
});

test("a model on this PC shows all it has here, also the weights from another repository", () => {
  const plan = { required_bytes: 17.3e9, total_bytes: 0 };
  const here = { assetRuntime: "images", isDownloaded: true, knownBytes: 14e6 };
  for (const asked of [plan, null, undefined]) {
    assert.match(card({ ...here, knownTotalBytes: 17.31e9 }, asked).text, /On device Safetensors 17\.3 GB/);
  }
  assert.match(card(here, plan).text, /14\.0 MB/);
});

test("with an empty plan, and for a chat model, the repository is what Download fetches", () => {
  for (const [assetRuntime, plan, size] of [["images", { required_bytes: 0, total_bytes: 0 }, "Whole repository, 204 GB"], [undefined, undefined, "204 GB"]] as const) {
    const { text, seen } = card({ assetRuntime }, plan);
    assert.equal(text, `Safetensors ${size} Download`);
    assert.equal(seen.choices, undefined);
  }
});

test("a chat model's card leaves out the files that another model on this PC has", () => {
  const shared = { sharedBytes: 200e9, downloadBytes: 4e9 };
  assert.equal(card({}, undefined, undefined, shared).text, "Safetensors 4.0 GB Download");
  assert.match(card({ isDownloaded: true }, undefined, undefined, shared).text, /204 GB/);
  // A plan has them left out already.
  const planned = card({ assetRuntime: "images" }, { required_bytes: 49.8e9, total_bytes: 5e9 }, undefined, shared);
  assert.equal(planned.text, "Safetensors 5.0 GB Download");
});

test("a built-in model whose Hub card names no task still downloads for its page", () => {
  assert.equal(catalogPageFor("nvidia/Cosmos3-Nano"), "video");
  assert.equal(catalogPageFor("MiniMaxAI/MiniMax-H3-Image"), "images");
  assert.equal(catalogPageFor("unsloth/Qwen3-8B"), undefined);
  assert.equal(catalogPageFor(null), undefined);
  assert.match(
    readSrc("features/hub/catalog/model-inspector.tsx"),
    /mediaTask\s*\? studioPageForTask\(mediaTask\)\s*: model\.isGguf\s*\? undefined\s*: catalogPageFor\(model\.hubRepoId\);/,
  );
});

test("the plan of LTX-2.3 and LTX-2.5 is asked for the one file of the repository that is loaded", () => {
  const plan = { required_bytes: 61.4e9, total_bytes: 0 };
  const asked = (repoId: string, assetRuntime: string) => card({ repoId, assetRuntime }, plan).seen.asked;
  assert.equal(asked("Lightricks/LTX-2.3", "video"), "ltx-2.3-22b-distilled.safetensors");
  assert.equal(asked("Lightricks/LTX-2.5", "video"), "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors");
  for (const repoId of ["unsloth/LTX-2.3-FP8", "Lightricks/LTX-2", "unsloth/MiniMax-H3"]) assert.equal(asked(repoId, "video"), undefined);
  // Nobody picked the file: as a pick it would start at once, without the window.
  assert.equal(card({ repoId: "Lightricks/LTX-2.5", assetRuntime: "video" }, plan).seen.picked, undefined);
  assert.match(card({ repoId: "Lightricks/LTX-2.3", assetRuntime: "video", isPartial: true, onRunPlanned: () => undefined }, plan).text, /^On device Safetensors 61\.4 GB Run$/);
});

test("a packed repository without a task on the Hub offers its image files, one without such files stays whole", () => {
  const packed = { repoId: "org/packed", untagged: true };
  const file = { filename: "diffusion_models/z_image_bf16.safetensors", bytes: 12.3e9 };
  const offered = card(packed, { required_bytes: 20e9, total_bytes: 20e9 }, undefined, null, [file]);
  assert.match(offered.text, /z_image_bf16\.safetensors 20\.0 GB Download/);
  assert.deepEqual([offered.seen.picked, offered.seen.runtime], [file.filename, "images"]);
  const whole = card(packed, undefined, undefined, null, []);
  assert.equal(whole.text, "Safetensors 204 GB Download");
  assert.equal(whole.seen.runtime, undefined);
  assert.equal(card({ repoId: "org/packed" }, undefined, undefined, null, [file]).seen.picked, undefined);
});

test("model inspector keeps header guesses out of assetRuntime and wires header support across Hub lists", () => {
  const inspector = readSrc("features/hub/catalog/model-inspector.tsx");
  assert.match(inspector, /assetRuntime=\{tagPage \?\?/);
  assert.match(inspector, /untagged=\{!tagPage && !model\.pipelineTag && !model\.task/);
  assert.match(inspector, /revision=\{model\.revision\}/);
  for (const rel of [
    "features/hub/catalog/model-card.tsx",
    "features/hub/catalog/models-catalog-rows.tsx",
    "features/hub/catalog/models-table.tsx",
  ]) {
    assert.match(readSrc(rel), /useHeaderPage\(/, rel);
  }
});

test("card discovery forgets stale revisions and saves confirmed files under the active revision", async () => {
  const calls: string[] = [];
  const effects: Array<() => void> = [];
  const file = { filename: "diffusion_models/model.safetensors", bytes: 4e9 };
  const runCard = async (info: { weightsBytes: number; totalBytes: number; revision?: string } | null, found: { filename: string; bytes: number }[], complete: boolean) => {
    calls.length = 0;
    effects.length = 0;
    const { SafetensorsDownloadCard } = loadWithStubs<{ SafetensorsDownloadCard: (props: object) => never }>(
      new URL("../src/features/hub/catalog/safetensors-download-card.tsx", import.meta.url),
      {
        "react/jsx-runtime": jsx,
        react: {
          useEffect: (fn: () => void) => { effects.push(fn); },
          useMemo: (make: () => unknown) => make(),
          useState: (init: unknown) => [init, noop],
        },
        "../lib/sdxl-checkpoints": {
          confirmedSdxlCheckpoints: async () => found,
          confirmedCheckComplete: () => complete,
          forgetSdxlCheckpoints: (repo: string, rev?: string) => calls.push(`forget:${repo}:${rev ?? ""}`),
          rememberedSdxlCheckpoints: () => undefined,
          rememberSdxlCheckpoints: (repo: string, _files: unknown, rev?: string) => calls.push(`remember:${repo}:${rev ?? ""}`),
        },
        "../download-manager/required-assets": {
          formatDownloadBytes,
          sharedFilesNote,
          imageCheckpointSelection: () => ({ active: undefined, selected: undefined }),
        },
        "./media-download-choices": { MediaDownloadChoices: () => null },
        "../download-manager/use-hub-download-queue": { useHubDownloadPlan: () => undefined, useHubQueue: noop },
        "../download-manager/hub-plan-progress": parts,
        "./use-required-assets-download": {
          useRequiredAssetsDownload: () => ({ plan: undefined, checking: false, checkpointInstalled: false, dialog: null }),
        },
        "@/features/media-catalog": { offerTitle },
        "@/lib/hf-endpoint": { useHfEndpoint: () => "hf" },
        "@/components/ui/tooltip": parts,
        "../download-manager": {
          useHttpPartialsResumable: () => true,
          useRepoDownload: () => ({ progress: null, cancelling: false, repoPeerActive: false, setExpectedBytes: noop }),
        },
        "../hooks/use-online-status": { useOnlineStatus: () => true },
        "../hooks/use-shared-bytes": { useSharedBytes: () => null },
        "../inventory": parts,
        "@/features/model-picker/components/model-selector/model-catalog": {
          artifactForRepoId: () => undefined,
          groupForRepoId: () => undefined,
          IMAGE_CATALOG: [],
          loadSpecFor,
          VIDEO_CATALOG,
        },
        "../stores/inventory-events": { bumpInventoryVersion: noop },
        "../lib/dataset-size": { fetchModelSize: async () => info },
        "../lib/delete-blocker": { deleteBlocker: () => null },
        "../lib/format": { formatBytes },
        "../lib/token-fingerprint": { fingerprintToken: () => "" },
        "../stores/hf-token-store": { useHfTokenStore: () => null },
        "./dot-tag": { DotTag: () => null },
        "./download-card": {
          CardDivider: () => null,
          DeleteConfirmDialog: () => null,
          DownloadActionButton: () => null,
          DownloadCard: part,
          ModelRunActionButton: () => null,
          useConfigureIntent: noop,
        },
        "./gguf-download-card": { QuantOptionsMenu: () => null },
        "./mlx-update-action": { MlxUpdateAction: () => null, useMlxRootUpdate: () => false },
        "./use-card-delete": { useCardDelete: () => ({ deleting: false, runDelete: noop }) },
        "./delete-impact": {
          DeleteImpactSummary: () => null,
          deleteConfirmGate: () => ({}),
          listedDependents: () => [],
          useDeleteImpact: noop,
        },
        "./use-download-card-state": {
          isRepoDownloadProgress: () => false,
          useDownloadCardState: () => ({ starting: false, disabled: false, onClick: noop }),
        },
      },
    );
    renderToStaticMarkup(createElement(() => SafetensorsDownloadCard({
      repoId: "org/packed",
      isDownloaded: false,
      isActive: false,
      isLoadingThisModel: false,
      untagged: true,
    })));
    for (const fn of effects) fn();
    await new Promise<void>((resolve) => setImmediate(resolve));
    await new Promise<void>((resolve) => setImmediate(resolve));
    return [...calls];
  };

  assert.deepEqual(
    await runCard({ weightsBytes: 4e9, totalBytes: 4e9, revision: "rev-1" }, [file], true),
    ["forget:org/packed:rev-1", "remember:org/packed:rev-1"],
  );
  assert.deepEqual(
    await runCard({ weightsBytes: 4e9, totalBytes: 4e9, revision: "rev-2" }, [], true),
    ["forget:org/packed:rev-2", "forget:org/packed:"],
  );
  assert.deepEqual(
    await runCard({ weightsBytes: 4e9, totalBytes: 4e9, revision: "rev-2" }, [], false),
    ["forget:org/packed:rev-2"],
  );
});

test("video files are offered too, also where the catalog names the repository only as another name of a model", () => {
  const file = { filename: "diffusion_models/minimax_h3_fl2va_int8.safetensors", bytes: 21e9, page: "video" };
  for (const props of [{ repoId: "org/packed", untagged: true }, { repoId: "Comfy-Org/MiniMax-H3", untagged: true }, { repoId: "org/packed", assetRuntime: "video" }]) {
    const { seen } = card(props, { required_bytes: 30e9, total_bytes: 30e9 }, undefined, null, [file]);
    assert.deepEqual([seen.picked, seen.runtime], [file.filename, "video"]);
  }
  assert.equal(card({ repoId: "Lightricks/LTX-2.3", assetRuntime: "video" }, null, undefined, null, [file]).seen.picked, undefined);
});
