// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { GgufVariantDetail } from "../src/features/hub/inventory/api.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import {
  type StubElement,
  loadWithStubs,
  stubJsxRuntime,
} from "./helpers/module-stubs.ts";

registerBundlerResolver();

const [ggufFit, variantSort, modelIdentity, ggufFilename, format, deleteBlocker] =
  await Promise.all([
    import("../src/lib/gguf-fit.ts"),
    import("../src/features/hub/lib/gguf-variant-sort.ts"),
    import("../src/features/hub/lib/model-identity.ts"),
    import("../src/features/hub/lib/gguf-filename.ts"),
    import("../src/features/hub/lib/format.ts"),
    import("../src/features/hub/lib/delete-blocker.ts"),
  ]);

const { leadingMediaGguf } = await import(
  "../src/features/model-picker/components/model-selector/leading-gguf.ts"
);
const LISTED_PICKER = {
  formatFootprintBytes: () => "",
  pinCoversId: () => false,
  pinKey: () => "",
  usePinnedModelsStore: () => undefined,
};
const GiB = 1024 ** 3;
const VARIANTS = [
  { quant: "Q4_K_M", filename: "Qwen3-8B-Q4_K_M.gguf", size_bytes: 4.68 * GiB },
  { quant: "Q8_0", filename: "Qwen3-8B-Q8_0.gguf", size_bytes: 8.11 * GiB },
  { quant: "BF16", filename: "Qwen3-8B-BF16.gguf", size_bytes: 15.26 * GiB },
];

type Card = {
  GgufDownloadCard: (props: Record<string, unknown>) => StubElement;
};

function loadCard(
  useState?: (initial: unknown) => [unknown, (next: unknown) => void],
  variants: GgufVariantDetail[] = VARIANTS,
  cardGb = 0,
): Card {
  const noop = () => undefined;
  const anyExport = new Proxy({}, { get: () => noop });
  return loadWithStubs<Card>(
    new URL(
      "../src/features/hub/catalog/gguf-download-card.tsx",
      import.meta.url,
    ),
    {
      react: {
        memo: (component: unknown) => component,
        useCallback: (fn: unknown) => fn,
        useEffect: noop,
        useMemo: (read: () => unknown) => read(),
        useState:
          useState ??
          ((initial: unknown) => [
            typeof initial === "function" ? initial() : initial,
            noop,
          ]),
      },
      "react/jsx-runtime": stubJsxRuntime(),
      "@/lib/gguf-fit": ggufFit,
      "../lib/delete-blocker": deleteBlocker,
      "../lib/gguf-variant-sort": variantSort,
      "../lib/model-identity": modelIdentity,
      "../lib/gguf-filename": ggufFilename,
      "../lib/format": format,
      "./use-gguf-variant-fetch-state": {
        useGgufVariantFetchState: () => ({
          variants,
          defaultVariant: "Q4_K_M",
          loading: false,
          error: null,
          refreshError: null,
          refresh: noop,
        }),
      },
      "../download-manager": {
        downloadManager: { probeAndAdopt: noop },
        pendingDrafterPresentation: () => null,
        useDownloadManagerStore: () => new Map(),
        useHttpPartialsResumable: () => false,
        useRepoDownload: () => ({ progress: null, cancelling: false }),
      },
      "../download-manager/use-hub-download-queue": {
        useHubDownloadPlan: () => null,
      },
      "./gguf-live-variant-states": {
        activeDownloadState: () => false,
        applyLiveGgufVariantStates: (variants: unknown) => variants,
        createLiveGgufVariantStatesSelector: noop,
        createScopedLiveGgufFilesSelector: noop,
        isScopedLiveVariant: () => false,
      },
      "../hooks/use-media-companion-bytes": {
        awaitsCompanions: () => false,
        ggufVariantFootprint: () => null,
        useMediaCompanionBytes: () => new Map(),
      },
      "./use-download-card-state": {
        useDownloadCardState: () => ({
          starting: false,
          ariaLabel: "Download",
          onClick: noop,
        }),
      },
      "./delete-impact": {
        DeleteImpactSummary: noop,
        deleteConfirmGate: () => ({ blocked: false }),
        listedDependents: () => [],
        useDeleteImpact: noop,
      },
      "./use-delete-confirm-action": {
        useDeleteConfirmAction: () => ({ deleting: false, runDelete: noop }),
      },
      "@/hooks/use-vram-budget-fraction": { useVramBudgetFraction: () => null },
      "../hooks/use-online-status": { useOnlineStatus: () => true },
      "../stores/hf-token-store": { useHfTokenStore: () => null },
      "./use-required-assets-download": {
        useRequiredAssetsDownload: () => ({ checking: false, request: noop }),
      },
      "../download-manager/hub-plan-progress": anyExport,
      "@/components/model-memory-bar": anyExport,
      "@/components/ui/dropdown-menu": anyExport,
      "@/components/ui/popover": anyExport,
      "@/components/ui/spinner": anyExport,
      "@/components/ui/tooltip": anyExport,
      "@/config/env": anyExport,
      "@/i18n": { useT: () => (key: string) => key },
      "@/features/chat": anyExport,
      "@/features/model-picker": { ...LISTED_PICKER, leadingMediaGguf },
      "@/features/media-catalog": {
        useMediaGgufHost: () => () => ({
          gpuGb: cardGb,
          systemRamGb: 24,
          hostPooledMemory: false,
          budgetKnown: true,
          isMac: false,
        }),
      },
      "@/lib/chevron-icons": anyExport,
      "@/lib/copy-to-clipboard": anyExport,
      "@/lib/toast": anyExport,
      "@/lib/utils": anyExport,
      "@hugeicons/core-free-icons": anyExport,
      "@/lib/hugeicons-derived": anyExport,
      "@/lib/copy-icon": anyExport,
      "@/lib/folder-icons": anyExport,
      "@hugeicons/react": anyExport,
      "../inventory": anyExport,
      "./dot-tag": anyExport,
      "./download-cancel-indicator": anyExport,
      "./download-card": anyExport,
      "./gguf-status-cards": anyExport,
    },
  );
}

function elements(node: unknown, out: StubElement[] = []): StubElement[] {
  if (Array.isArray(node)) {
    for (const child of node) elements(child, out);
  } else if (node && typeof node === "object" && "props" in node) {
    const element = node as StubElement;
    out.push(element);
    for (const value of Object.values(element.props)) elements(value, out);
  }
  return out;
}

function renderOnMac(unifiedLoadBudgetGb: number | null) {
  const tree = loadCard().GgufDownloadCard({
    repoId: "unsloth/Qwen3-8B-GGUF",
    isActive: false,
    activeQuant: null,
    isLoadingThisModel: false,
    gpuGb: 24,
    gpuCount: 1,
    systemRamGb: 9,
    unifiedLoadBudgetGb,
  });
  const nodes = elements(tree);
  const trigger = nodes.find(
    (node) => "fit" in node.props && "lookupTableBytes" in node.props,
  );
  const rows = nodes
    .map(
      (node) => node.props.item as { quant: string; fit: string } | undefined,
    )
    .filter((item) => item !== undefined);
  const badge = trigger
    ? (trigger.type as (props: unknown) => unknown)(trigger.props)
    : null;
  return {
    recommended: trigger?.props.quant,
    recommendedFit: trigger?.props.fit,
    fits: Object.fromEntries(rows.map((row) => [row.quant, row.fit])),
    tooltip: elements(badge)
      .flatMap((node) => [node.props.children].flat())
      .filter((child) => typeof child === "string"),
  };
}

test("a downloaded Speak file only wins for the requested audio tool", () => {
  const card = loadCard(undefined, [
    { ...VARIANTS[0], downloaded: true, audio_tools: ["speak"] },
    { ...VARIANTS[1], audio_tools: ["speak", "clone"] },
  ]);
  const pick = (startTool: string) =>
    elements(card.GgufDownloadCard({
      repoId: "community/voices",
      startQuant: "Q8_0",
      startTool,
    })).find((node) => "lookupTableBytes" in node.props)?.props.quant;
  assert.equal(pick("speak"), "Q4_K_M");
  assert.equal(pick("clone"), "Q8_0");
});

test("a background Speak download cannot override Clone, but an explicit file can", () => {
  const repoId = "community/voices";
  for (const adopted of [true, false]) {
    const card = loadCard((initial) => {
      const value = typeof initial === "function" ? initial() : initial;
      return [value?.repoId === repoId ? { repoId, quant: "Q4_K_M", adopted } : value, () => {}];
    }, [
      { ...VARIANTS[0], audio_tools: ["speak"] },
      { ...VARIANTS[1], audio_tools: ["clone"] },
    ]);
    const tree = card.GgufDownloadCard({ repoId, startQuant: "Q8_0", startTool: "clone" });
    const trigger = elements(tree).find((node) => "lookupTableBytes" in node.props);
    assert.equal(trigger?.props.quant, adopted ? "Q8_0" : "Q4_K_M");
  }
});

test("the Hub card of a picture model starts on the file the Images page offers", () => {
  const files = (partial?: string) =>
    [
      { quant: "Q2_K", filename: "q-Q2_K.gguf", size_bytes: 7.2 * GiB },
      { quant: "Q4_K_M", filename: "q-Q4_K_M.gguf", size_bytes: 12.4 * GiB },
      { quant: "Q8_0", filename: "q-Q8_0.gguf", size_bytes: 20.8 * GiB },
    ].map((file) => ({ ...file, partial: file.quant === partial }));
  const pick = (gpuGb: number, mediaPage?: string, partial?: string) =>
    elements(
      loadCard(undefined, files(partial), gpuGb).GgufDownloadCard({
        repoId: "unsloth/Qwen-Image-2512-GGUF",
        gpuGb,
        gpuCount: 1,
        systemRamGb: 24,
        mediaPage,
      }),
    ).find((node) => "lookupTableBytes" in node.props)?.props.quant;
  for (const gpuGb of [8, 11, 12, 24]) assert.equal(pick(gpuGb, "images"), "Q4_K_M", `${gpuGb} GB`);
  assert.equal(pick(12), "Q2_K", "a chat model keeps the largest file that fits on the card");
  assert.equal(pick(12, "images", "Q8_0"), "Q8_0", "a stopped download goes on");
  const h3 = ["fl2va_pruned-UD-Q3_K_XL", "ref2va_pruned-Q3_K"].map((name, i) => ({
    quant: `minimax_h3_${name}`, filename: `minimax_h3_${name}.gguf`, size_bytes: 8 * GiB, downloaded: i === 1,
  }));
  const card = loadCard(undefined, h3, 12).GgufDownloadCard({
    repoId: "unsloth/MiniMax-H3-GGUF", gpuGb: 12, gpuCount: 1, systemRamGb: 24, mediaPage: "video",
  });
  assert.equal(elements(card).find((node) => "lookupTableBytes" in node.props)?.props.quant, h3[1].quant, "the file on the disk");
});

test("the Hub GGUF card recommends a quant inside the Mac's Metal load budget", () => {
  const card = renderOnMac(7.5);
  assert.equal(card.recommended, "Q4_K_M");
  assert.equal(card.recommendedFit, "fits");
  assert.deepEqual(card.fits, {
    Q4_K_M: "fits",
    BF16: "marginal",
    Q8_0: "marginal",
  });
});

test("without a Metal budget the Hub GGUF card keeps ranking by memory", () => {
  const card = renderOnMac(null);
  assert.equal(card.recommended, "BF16");
  assert.deepEqual(card.fits, { BF16: "fits", Q8_0: "fits", Q4_K_M: "fits" });
});

test("an over-budget quant on a Mac points at the Metal budget, not the VRAM Budget", () => {
  const mac = renderOnMac(3);
  assert.equal(mac.recommendedFit, "marginal");
  assert.ok(mac.tooltip.includes("picker.unifiedTightFitHint"));
  const discrete = loadCard().GgufDownloadCard({
    repoId: "unsloth/Qwen3-8B-GGUF",
    isActive: false,
    activeQuant: null,
    isLoadingThisModel: false,
    gpuGb: 6.5,
    gpuCount: 1,
    systemRamGb: 32,
  });
  const trigger = elements(discrete).find(
    (node) => "lookupTableBytes" in node.props,
  );
  assert.equal(trigger?.props.fit, "marginal");
  const tooltip = elements(
    (trigger?.type as (props: unknown) => unknown)(trigger?.props),
  ).flatMap((node) => [node.props.children].flat());
  assert.ok(tooltip.some((child) => String(child).includes("VRAM Budget")));
});

test("starting a download pins the recommended quant so a moving Metal budget keeps the transfer on the card", () => {
  const writes: unknown[] = [];
  const tree = loadCard((initial) => [
    typeof initial === "function" ? initial() : initial,
    (next) => writes.push(next),
  ]).GgufDownloadCard({
    repoId: "unsloth/Qwen3-8B-GGUF",
    isActive: false,
    activeQuant: null,
    isLoadingThisModel: false,
    gpuGb: 24,
    gpuCount: 1,
    systemRamGb: 9,
    unifiedLoadBudgetGb: 7.5,
  });
  const download = elements(tree).find(
    (node) => node.type === "button" && node.props["aria-label"] === "Download",
  );
  assert.ok(download);
  (download.props.onClick as () => void)();
  assert.ok(
    writes.some(
      (write) =>
        typeof write === "object" &&
        write !== null &&
        (write as { quant?: string }).quant === "Q4_K_M" &&
        (write as { userPicked?: boolean }).userPicked === true,
    ),
  );
});

test("the Hub offers a Strata table for download and hides Run once cached", () => {
  const filename = "Qwen4-35B-A3B-PLE-Q8_0.gguf";
  function card(file: string, downloaded: boolean, companion: boolean) {
    return elements(loadCard(undefined, [{ ...VARIANTS[1], filename: file, downloaded, is_strata_ple: companion }])
      .GgufDownloadCard({
        repoId: "strata-engine/Qwen4-35B-A3B-Strata",
        preferredFile: file,
        onRun: () => assert.fail("rendering must not load the file"),
      }));
  }
  const download = card(filename, false, true).find(node => node.props["aria-label"] === "Download");
  assert.ok(download);
  assert.ok(!download.props.disabled);
  for (const [file, companion] of [[filename, true], [filename, false], [VARIANTS[1].filename, false]] as const) {
    const hasRun = card(file, true, companion).some(node =>
      String(node.props.label ?? "").startsWith("Configure and run "),
    );
    assert.equal(hasRun, !companion);
  }
});

test("until the memory of this computer is known, the card picks the recommended file, not the smallest", () => {
  const smallest = { quant: "Q2_K", filename: "Qwen3-8B-Q2_K.gguf", size_bytes: 3.06 * GiB };
  const card = loadCard(undefined, [smallest, ...VARIANTS] as GgufVariantDetail[]);
  const pick = (memory: object) =>
    elements(
      card.GgufDownloadCard({
        repoId: "unsloth/Qwen3-8B-GGUF",
        isActive: false,
        activeQuant: null,
        isLoadingThisModel: false,
        ...memory,
      }),
    ).find((node) => "fit" in node.props && "lookupTableBytes" in node.props)?.props.quant;
  assert.equal(pick({}), "Q4_K_M");
  assert.equal(pick({ gpuGb: 24, systemRamGb: 64 }), "BF16");
  assert.equal(pick({ gpuGb: 2, systemRamGb: 1 }), "Q2_K");
});
