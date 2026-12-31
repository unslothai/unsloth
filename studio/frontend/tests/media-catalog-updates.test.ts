// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  EMPTY_MEDIA_CATALOG,
  type MediaCatalog,
  type RemoteArtifact,
  type RemoteGroup,
  type RemoteSettings,
  lookupRecommendedSettings,
  mergeCatalog,
  mergeMediaCatalog,
  parseMediaCatalog,
} from "../src/features/media-catalog/media-catalog.ts";
import {
  type StarterDownloads,
  type StarterHost,
  hasImageModel,
  licenseNoteFor,
  promptAfterStarter,
  starterCards,
} from "../src/features/media-catalog/starter-choice.ts";
import { leadingMediaGguf } from "../src/features/model-picker/components/model-selector/leading-gguf.ts";
import {
  IMAGE_CATALOG,
  artifactForRepoId,
  groupForRepoId,
  loadSpecFor,
} from "../src/features/model-picker/components/model-selector/model-catalog.ts";

import { readSrc } from "./helpers/kit.ts";

const shipped = parseMediaCatalog(
  JSON.parse(readFileSync(new URL("../../backend/assets/media-models.json", import.meta.url), "utf8")),
) as MediaCatalog;
const merged = mergeMediaCatalog(shipped);

const remoteGroup = (canonicalId: string, rows: Partial<RemoteArtifact>[], aliases: string[] = []): RemoteGroup => ({
  canonicalId,
  scope: "image",
  displayName: "New name",
  description: "Text-to-image",
  aliases,
  artifacts: rows.map((row) => ({
    repoId: canonicalId,
    format: "bf16",
    loadKind: "pipeline",
    label: "BF16",
    approxSizeGb: 20,
    ...row,
  })),
});

test("a payload of another shape is refused, so the bundled lists stay", () => {
  for (const raw of [null, "x", {}, { ...shipped, schemaVersion: 2 }, { schemaVersion: 1, updated: "2026-01-01" }]) {
    assert.equal(parseMediaCatalog(raw), null);
  }
});

test("an update adds and relabels, but never lifts a gate, lowers a size or takes another model's id", () => {
  const gated = "ideogram-ai/ideogram-4-nf4-diffusers";
  const list = mergeCatalog(
    IMAGE_CATALOG,
    [
      remoteGroup("ideogram-ai/ideogram-4", [{ repoId: gated, approxSizeGb: 1, gated: false, label: "Small" }]),
      remoteGroup(
        "unsloth/Next-Image",
        [{ loadKind: "single_file", filename: "next.safetensors" }, { repoId: "unsloth/Z-Image-Turbo" }],
        ["unsloth/Qwen-Image"],
      ),
    ],
    "image",
  );
  const own = artifactForRepoId(gated, IMAGE_CATALOG)?.artifact;
  assert.deepEqual(artifactForRepoId(gated, list)?.artifact, { ...own, label: "Small" });
  assert.deepEqual(loadSpecFor("unsloth/Next-Image", list), { kind: "single_file", filename: "next.safetensors" });
  for (const id of ["unsloth/Z-Image-Turbo", "unsloth/Qwen-Image"]) {
    assert.equal(groupForRepoId(id, list)?.canonicalId, id);
  }
});

const settings = (rows: RemoteSettings[]) => mergeMediaCatalog({ ...EMPTY_MEDIA_CATALOG, settings: rows });

test("a published recipe covers every version of its model, the most specific one wins, and a local folder takes none", () => {
  const lists = settings([
    { scope: "image", model: "unsloth/Z-Image-Turbo", steps: 10, guidance: 1 },
    { scope: "image", model: "unsloth/Z-Image-Turbo-GGUF", steps: 11, guidance: 1 },
    { scope: "image", model: "unsloth/Z-Image-Turbo-GGUF", steps: 12, guidance: 1, file: "q2_k", note: "Draft" },
    { scope: "video", model: "unsloth/Z-Image-Turbo", steps: 99, guidance: 1 },
  ]);
  const steps = (id: string, file?: string) => lookupRecommendedSettings(id, "image", lists, file)?.steps;
  assert.equal(steps("unsloth/Z-Image-Turbo"), 10);
  assert.equal(steps("Tongyi-MAI/Z-Image-Turbo"), 10);
  assert.equal(steps("unsloth/Z-Image-Turbo-GGUF"), 11);
  assert.equal(steps("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q2_K.gguf"), 12);
  assert.equal(steps("unsloth/Z-Image-Turbo-GGUF/z-image-turbo-Q2_K.gguf"), 12);
  for (const id of ["unsloth/Qwen-Image", "/unsloth/Z-Image-Turbo", "C:\\unsloth\\Z-Image-Turbo", "./unsloth/x"]) {
    assert.equal(steps(id), undefined, id);
  }
});

const host = (hostClass: StarterHost["hostClass"], gpuGb: number, systemRamGb: number, isMac = false): StarterHost => ({
  hostClass,
  budgetKnown: true,
  isMac,
  budget: { gpuGb, systemRamGb, hostPooledMemory: isMac },
});
const mac = (gb: number) => host("gguf-only", gb, gb, true);
const cpu = (gb: number) => host("cpu-only", 0, gb);
const nvidia = (gpuGb: number, systemRamGb: number): StarterHost => ({
  ...host("dense-quant", gpuGb, systemRamGb),
  budget: { gpuGb, systemRamGb, denseQuantSchemes: ["fp8", "int8"], quantisedStreaming: true },
});
const torchFree = (host: StarterHost): StarterHost => ({ ...host, hostClass: "torch-free" });

const cardsOf = (scope: "image" | "video", on: StarterHost, downloads?: StarterDownloads) =>
  starterCards(shipped.starters.filter((s) => s.scope === scope), merged, on, downloads);

test("every starter names a listed model and only files of that model", () => {
  for (const entry of shipped.starters) {
    const own = groupForRepoId(entry.model, merged[entry.scope]);
    assert.ok(own, entry.id);
    for (const file of entry.files) {
      const hit = artifactForRepoId(file.repoId, merged[entry.scope]);
      assert.equal(hit?.group.displayName, own.displayName, file.repoId);
      assert.equal(hit?.artifact.format === "gguf", Boolean(file.variants), file.repoId);
    }
  }
});

test("each computer is offered the versions it can load, with their real download size", () => {
  for (const [on, scope, id, repo, bytes] of [
    [nvidia(8, 32), "image", "image-edit", "unsloth/flux-3-image-klein-GGUF", 3929944992 + 4616620366],
    [nvidia(32, 64), "image", "image-best", "unsloth/Qwen-Image-2.1", 17820000000],
    [host("accelerated", 48, 64), "image", "image-best", "unsloth/Qwen-Image-2.1", 33130000000],
    [mac(64), "video", "video-sound", "unsloth/LTX-2.5-GGUF", 14000234880 + 22218334940],
    [torchFree(mac(64)), "video", "video-sound", "unsloth/LTX-2.5-GGUF", 14000234880 + 29076773396],
  ] as const) {
    const option = cardsOf(scope, on).find((c) => c.entry.id === id)?.option;
    assert.deepEqual([option?.id, option?.downloadBytes], [repo, bytes]);
  }
  for (const on of [mac(64), cpu(64), torchFree(mac(64)), torchFree(cpu(64)), torchFree(nvidia(24, 64))]) {
    const cards = [...cardsOf("image", on), ...cardsOf("video", on)];
    assert.ok(cards.length > 1 && cards.every((c) => c.option.meta.isGguf && c.option.meta.ggufFilename));
  }
});

// Every file of these repositories, as the model list gets them.
const REPOS: Record<string, { default: string; files: [quant: string, filename: string, mib: number][] }> = JSON.parse(
  readFileSync(new URL("./fixtures/media-gguf-files.json", import.meta.url), "utf8"),
);
const vulkan = (cardGb: number, ram: number, own = cardGb > 0): StarterHost => {
  const on = cpu(ram);
  return { ...on, budget: { ...on.budget, vulkanCardGb: cardGb, vulkanCardHasOwnMemory: own } };
};

// Between these sizes the card may name another quant: it knows the size of the text encoder, the list estimates it.
test("a starter card orders the file that the model list recommends on the same computer", () => {
  const seen = new Set<string>();
  const computers: [string, StarterHost][] = [
    ...[0, 4, 6, 8, 10, 12, 16].flatMap((gb) => [10, 20, 32, 64].map((ram) => [`${gb} GB with Vulkan, ${ram} GB of RAM`, vulkan(gb, ram)] as [string, StarterHost])),
    ...[6, 8, 12, 16, 24].flatMap((gb) => [16, 32, 64].map((ram) => [`${gb} GB card, ${ram} GB of RAM`, torchFree(nvidia(gb, ram))] as [string, StarterHost])),
    ...[32, 128].map((gb) => [`Mac with ${gb} GB`, mac(gb)] as [string, StarterHost]),
  ];
  for (const [name, on] of computers) {
    for (const { entry, option } of [...cardsOf("image", on), ...cardsOf("video", on)]) {
      if (!option.meta.isGguf) continue;
      const repo = REPOS[option.id];
      const files = repo.files.map(([quant, filename, mib]) => ({ quant, filename, size_bytes: mib * 1024 ** 2 }));
      const { gpuGb, systemRamGb, hostPooledMemory = false, vulkanCardGb } = on.budget;
      const listed = leadingMediaGguf(option.id, files, repo.default, entry.scope === "image", {
        gpuGb, systemRamGb, hostPooledMemory, budgetKnown: true, isMac: on.isMac, vulkanCardGb,
      });
      assert.equal(option.meta.ggufFilename, listed?.filename, `${entry.id}, ${name}`);
      seen.add(entry.id);
    }
  }
  assert.deepEqual([...seen].sort(), ["image-best", "image-combine", "image-edit", "video-photo", "video-sound"]);
});

test("where only Vulkan reaches the card, a starter looks at that card", () => {
  const best = (on: StarterHost) => cardsOf("image", on).find((c) => c.entry.id === "image-best")?.option;
  assert.equal(best(cpu(32))?.meta.ggufVariant, "Q6_K");
  for (const [gb, quant] of [[0, "Q4_K_M"], [6, "Q4_K_M"], [8, "Q4_K_M"], [12, "Q6_K"]] as const) {
    assert.equal(best(vulkan(gb, 32))?.meta.ggufVariant, quant, `${gb} GB`);
  }
  assert.equal(best(vulkan(8, 32))?.downloadBytes, 4199565024 + 6983238480);
  // 16 GB of RAM: the card holds the picture model, so the cards stay, but not where the chip shares the RAM.
  const ids = (on: StarterHost) => cardsOf("image", on).map((c) => c.entry.id);
  assert.deepEqual([ids(cpu(10)), ids(vulkan(12, 10, false)), ids(vulkan(12, 10))], [[], [], ["image-edit", "image-best"]]);
  assert.match(readSrc("features/media-catalog/use-starter-cards.ts"), /const vulkanCardGb = useVulkanMediaCardGb\(\);/);
});

test("a card that does not fit, or a computer not yet known, offers nothing", () => {
  assert.deepEqual(cardsOf("image", mac(8)), []);
  assert.ok(cardsOf("image", mac(16)).length > 0);
  assert.deepEqual(cardsOf("image", { ...nvidia(24, 64), budgetKnown: false }), []);
});

test("what is on disk leads and is loaded: a gated repo or another quant, but not another checkpoint", () => {
  const have = (repo: string, quant?: string, filename = ""): StarterDownloads => ({
    repos: new Set([repo]),
    variants: quant ? { [repo]: [{ quant, filename, sizeBytes: 7640860480 }] } : {},
  });
  const sound = (on: StarterHost, downloads?: StarterDownloads) =>
    cardsOf("video", on, downloads).find((c) => c.entry.id === "video-sound")?.option;
  assert.equal(sound(nvidia(96, 256))?.id, "unsloth/LTX-2.5-GGUF");
  assert.equal(sound(nvidia(96, 256), have("lightricks/ltx-2.5-diffusers"))?.id, "Lightricks/LTX-2.5-Diffusers");

  const q8 = "qwen-image-2.1-Q8_0.gguf";
  const [first] = cardsOf("image", mac(64), have("unsloth/qwen-image-2.1-gguf", "Q8_0", q8));
  assert.deepEqual([first.option.downloaded, first.option.meta.ggufFilename], [true, q8]);

  const dev = sound(mac(64), have("unsloth/ltx-2.5-gguf", "Q4_K_M", "ltx-2.5-22b-dev-Q4_K_M.gguf"));
  assert.equal(dev?.downloaded, false);
  assert.equal(dev?.meta.ggufFilename, "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf");
  // A listing names a file in a folder by its whole path.
  const path = "distilled/ltx-2.5-22b-distilled-Q4_K_M";
  const kept = sound(mac(64), have("unsloth/ltx-2.5-gguf", path, `${path}.gguf`));
  assert.deepEqual([kept?.downloaded, kept?.meta.ggufVariant, kept?.meta.ggufFilename], [true, path, `${path}.gguf`]);
});

test("a card's example fills an empty box or another card's example, never the user's own words", () => {
  const [first, second] = shipped.starters;
  assert.equal(promptAfterStarter(second.prompt, first, shipped.starters), first.prompt);
  assert.equal(promptAfterStarter("my cat", first, shipped.starters), "my cat");
});

test("the image cards go once any whole image model is on this computer", () => {
  assert.equal(hasImageModel([{ task: "text-generation" }, { task: null }, { task: "text-to-video" }]), false);
  assert.equal(hasImageModel([{ task: "text-to-image", partial: true }]), false);
  assert.equal(hasImageModel([{ task: "text-to-image", companion_prefetch: true }]), false);
  assert.equal(hasImageModel([{ task: "text-generation" }, { task: "text-to-image", partial: false }]), true);
});

test("every repository of a limited model carries its license limit into the download question", () => {
  const limits: [string, string | null][] = [
    ["MiniMaxAI/MiniMax-H3-Image", "Not licensed in the US, EU, UK or South Korea."],
    ["unsloth/MiniMax-H3-Image-GGUF", "Not licensed in the US, EU, UK or South Korea."],
    ["unsloth/qwen-image-2.1-gguf", "Not for commercial use."],
    ["unsloth/Qwen-Image-2.1-FP8", "Not for commercial use."],
    ["black-forest-labs/flux-3-image-klein", "Commercial use only under $5M yearly revenue."],
    ["unsloth/LTX-2.5-GGUF", "Commercial use only under $10M yearly revenue."],
    ["MiniMaxAI/MiniMax-H3", "Not licensed in the US, EU, UK or South Korea."],
    ["unsloth/Qwen-Image-2.1-Turbo-GGUF", "Not for commercial use."],
    ["unsloth/Z-Image-Turbo-GGUF", null],
    ["unsloth/Wan2.2-TI2V-5B-GGUF", null],
    ["/models/my-own.gguf", null],
    ["", null],
  ];
  for (const [repoId, note] of limits) assert.equal(licenseNoteFor(repoId, merged), note, repoId);
  const dialog = readSrc("components/image-download-consent-dialog.tsx");
  assert.match(dialog, /const license = blocked \? null : licenseNoteFor\(repoId, currentMediaCatalog\(\)\);/);
  assert.match(dialog, /\{license && \(/);
  assert.match(readSrc("features/chat/create-image-download-dialog.tsx"), /repoId=\{pending\.repoId\}/);
  const offer = readSrc("features/images/edit-bar/edit-offer.tsx");
  assert.match(offer, /note: entry\.note,/);
  assert.match(offer, /<InfoHint>\{note\}<\/InfoHint>/);
});
