// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import {
  checkpointQuantFormat,
  hasRecommendedCheckpointLikes,
  matchesFormat,
  matchesRecommended,
  loadsOnTorchCpu,
  matchesRecommendedDiffusion,
  runsRecommendedFormat,
  sortNeedsLikes,
} from "../src/features/hub/lib/format-filters.ts";
import { readSrcAsync } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { matchesRecommendedBrowse } = await import(
  "../src/features/hub/lib/recommended-browse.ts"
);

const gguf = { id: "unsloth/Qwen3.6-27B-GGUF", isGguf: true };
const fp8 = { id: "unsloth/Qwen3.6-27B-FP8", isGguf: false };
const fp8Dynamic = {
  id: "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
  isGguf: false,
};
const nvfp4 = { id: "unsloth/Qwen3.6-27B-NVFP4", isGguf: false };
const bf16 = { id: "unsloth/Qwen3.6-27B", isGguf: false };

test("checkpoint quant format comes from the repo name or the fp8 quant config", () => {
  assert.equal(checkpointQuantFormat(fp8), "fp8");
  assert.equal(checkpointQuantFormat(fp8Dynamic), "fp8");
  assert.equal(checkpointQuantFormat(nvfp4), "nvfp4");
  assert.equal(checkpointQuantFormat(bf16), null);
  assert.equal(checkpointQuantFormat({ ...bf16, quantMethod: "fp8" }), "fp8");
  // A mixed NVFP4 / FP8 checkpoint needs NVFP4 hardware.
  const mixed = {
    id: "primitive-ai/Qwen3.8-Flash-Next-mixed-NVFP4-FP8",
    isGguf: false,
  };
  assert.equal(checkpointQuantFormat(mixed), "nvfp4");
  assert.equal(matchesRecommended(mixed, ["fp8"]), false);
  assert.equal(matchesRecommended(mixed, ["fp8", "nvfp4"]), true);
  // FP8 bases re-quantized to another scheme are not FP8 checkpoints.
  for (const id of [
    "tcclaviger/Qwen3.8-Flash-Next-MXFP4-FP8-GPTQ",
    "StillDeadcode/qwen3.8-next-flash-fp8-iq4r-moe",
    "someone/Llama-FP8-AWQ",
  ]) {
    assert.equal(checkpointQuantFormat({ id, isGguf: false }), null, id);
  }
  assert.equal(checkpointQuantFormat({ ...fp8, quantMethod: "gptq" }), null);
  // A GGUF repo named after an FP8 base is still a GGUF.
  assert.equal(
    checkpointQuantFormat({ id: "unsloth/X-FP8-GGUF", isGguf: true }),
    null,
  );
});

test("Recommended lists every GGUF and only the checkpoints this GPU runs natively", () => {
  assert.equal(matchesRecommended(gguf, []), true);
  assert.equal(matchesRecommended(bf16, ["fp8", "nvfp4"]), false);
  // CPU, Mac, Ampere: no FP8 / NVFP4.
  assert.equal(matchesRecommended(fp8, []), false);
  assert.equal(matchesRecommended(nvfp4, []), false);
  // Ada / Hopper: FP8 only.
  assert.equal(matchesRecommended(fp8, ["fp8"]), true);
  assert.equal(matchesRecommended(nvfp4, ["fp8"]), false);
  // Blackwell: both.
  assert.equal(matchesRecommended(nvfp4, ["fp8", "nvfp4"]), true);
});

test("Recommended browsing needs 10 likes on Unsloth's own checkpoints and none on others'", async () => {
  assert.equal(hasRecommendedCheckpointLikes({ ...gguf, likes: 0 }), true);
  assert.equal(hasRecommendedCheckpointLikes({ ...fp8Dynamic, likes: 0 }), true);
  assert.equal(hasRecommendedCheckpointLikes(fp8), false);
  assert.equal(hasRecommendedCheckpointLikes({ ...fp8, likes: 9 }), false);
  assert.equal(hasRecommendedCheckpointLikes({ ...fp8, likes: 10 }), true);
  // A safetensors repo may be cross-tagged "gguf" for a stray .gguf file.
  const crossTagged = {
    id: "unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B",
    isGguf: true,
    tags: ["transformers", "safetensors", "gguf"],
  };
  assert.equal(
    hasRecommendedCheckpointLikes({ ...crossTagged, likes: 2 }),
    false,
  );
  assert.equal(
    hasRecommendedCheckpointLikes({ ...crossTagged, likes: 10 }),
    true,
  );
  assert.equal(
    hasRecommendedCheckpointLikes({ ...gguf, tags: ["safetensors", "gguf"] }),
    true,
  );
  const rule = await readSrcAsync("features/hub/lib/recommended-browse.ts");
  assert.match(
    rule,
    /\(!browsing \|\|[\s\S]{0,240}hasRecommendedCheckpointLikes\(result\)\)\) &&\s*runnable/,
  );
  const page = await readSrcAsync("features/hub/hub-page.tsx");
  assert.match(
    page,
    /matchesFormat\(row\.result\.isGguf, "gguf"\)\s*\?[\s\S]{0,140}isDiffusionRow\(row\) \|\| hasRecommendedCheckpointLikes\(row\.result\)\s*:\s*runsRecommendedFormat\(/,
  );
  assert.match(page, /\.slice\(0, FEED_TRENDING_CARDS\)/);
  const feed = await readSrcAsync("features/hub/hooks/use-hub-feed.ts");
  assert.match(feed, /tags: withoutGgufTag\(preset\.tags\)/);
  assert.match(feed, /const FEED_PAGE_SIZE = 24;/);
});

test("image and video models skip the likes rules and list full-precision checkpoints", async () => {
  const fluxBf16 = { id: "unsloth/flux-3-image-klein", isGguf: false };
  assert.equal(matchesRecommendedDiffusion(fluxBf16, []), true);
  assert.equal(matchesRecommended(fluxBf16, []), false);
  assert.equal(
    matchesRecommendedDiffusion(
      { id: "unsloth/flux-3-image-klein-GGUF", isGguf: true },
      [],
    ),
    true,
  );
  // Quantized checkpoints still need a GPU that runs them natively.
  const fluxFp8 = { id: "unsloth/flux-3-image-klein-FP8", isGguf: false };
  assert.equal(matchesRecommendedDiffusion(fluxFp8, []), false);
  assert.equal(matchesRecommendedDiffusion(fluxFp8, ["fp8"]), true);
  const page = await readSrcAsync("features/hub/hub-page.tsx");
  assert.match(
    page,
    /isDiffusionRow\(row\) \? diffusionQuantFormats : checkpointQuantFormats/,
  );
  assert.match(
    page,
    /searchBrowsing,\s*isDiffusionResult\(result\),\s*quantFormats,/,
  );
});

test("Newest and Recently updated list every publisher's new GGUF under Recommended", async () => {
  const browse = (row: { id: string; isGguf: boolean }, sort: string) =>
    matchesRecommendedBrowse(
      { ...row, downloads: 0, likes: 0 },
      [],
      true,
      false,
      true,
      sortNeedsLikes(sort),
    );
  const fresh = { id: "someone/Fresh-4B-GGUF", isGguf: true };
  for (const sort of ["createdAt", "lastModified"]) {
    assert.equal(browse(fresh, sort), true, sort);
    assert.equal(browse({ id: "someone/Fresh-4B", isGguf: false }, sort), false, sort);
  }
  for (const sort of ["fresh", "trendingScore", "downloads", "likes"]) {
    assert.equal(browse(fresh, sort), false, sort);
  }
  assert.match(
    await readSrcAsync("features/hub/hub-page.tsx"),
    /const needsLikes = mode !== "search" \|\| sortNeedsLikes\(effectiveSort\);/,
  );
});

test("the GGUF filter stays a plain format match", () => {
  assert.equal(matchesFormat("gguf", "gguf"), true);
  assert.equal(matchesFormat("safetensors", "gguf"), false);
  assert.equal(matchesFormat("gguf", "recommended"), true);
});

test("the likes threshold only curates Recommended, and Recommended is the default", async () => {
  const page = await readSrcAsync("features/hub/hub-page.tsx");
  assert.match(
    page,
    /if \(format !== "recommended"\) \{\s*return matchesFormat\(detectResultFormat\(result\), format\);\s*\}\s*if \(diffusion\) return matchesRecommendedDiffusion\(result, quantFormats\);\s*return matchesRecommendedBrowse\(\s*result,\s*quantFormats,\s*browsing,\s*runsMlx,\s*loadsCpuCheckpoints,\s*needsLikes,?\s*\);/,
  );
  assert.match(
    await readSrcAsync("features/hub/lib/recommended-browse.ts"),
    /\(!browsing \|\|\s*\(\(\(!needsLikes && result\.isGguf\) \|\|\s*resolveOwnerProviderLogo/,
  );
  // The search's skip test follows the formats' contents: a system poll's new array must not restart it.
  assert.match(
    page,
    /const quantFormatsKey = checkpointQuantFormats\.join\(","\);[\s\S]{0,600}\[\s*effectiveDiscoverFormat,\s*searchBrowsing,\s*quantFormatsKey,\s*servesMlx,\s*loadsCpuCheckpoints,\s*needsLikes,?\s*\]/,
  );
  assert.match(
    page,
    /matchesDiscoverFormat\(\s*row\.result,\s*effectiveDiscoverFormat,\s*!hasQuery,\s*isDiffusionRow\(row\),/,
  );
  assert.doesNotMatch(page, /preset\?\.format \?\? "gguf"/);
  const channels = await readSrcAsync("features/hub/lib/channels.ts");
  assert.match(
    channels,
    /id: "unsloth-trending",[\s\S]*?format: "recommended"/,
  );
});

test("the chat picker lists FP8 / NVFP4 checkpoints the GPU runs, whatever their size", async () => {
  const { isCapableCheckpointQuant } = await import(
    "../src/features/model-picker/components/model-selector/recommended-fit.ts"
  );
  assert.equal(isCapableCheckpointQuant(fp8.id, undefined, ["fp8"]), true);
  assert.equal(isCapableCheckpointQuant(fp8.id, undefined, []), false);
  assert.equal(isCapableCheckpointQuant(nvfp4.id, undefined, ["fp8"]), false);
  assert.equal(
    isCapableCheckpointQuant("unsloth/X-FP8-GGUF", undefined, ["fp8"]),
    false,
  );
  // The listing's GGUF verdict wins over an id without a -GGUF suffix.
  assert.equal(
    isCapableCheckpointQuant("someone/Model-FP8", undefined, ["fp8"], true),
    false,
  );

  const picker = await readSrcAsync(
    "features/model-picker/components/model-selector/pickers.tsx",
  );
  assert.match(picker, /matchesTask: chatSupportedCheckpointQuant\(r\)/);
  // Only the quant-method check is waived: an FP8 image model is still not a chat model.
  assert.match(
    picker,
    /runsCheckpointQuant\(r\) &&\s*VLLM_CHECKPOINT_QUANTS\.has\(r\.quantMethod\?\.toLowerCase\(\) \?\? ""\) &&\s*isChatSupported\(\{ \.\.\.r, quantMethod: undefined \}\)/,
  );
  assert.match(
    picker,
    /VLLM_CHECKPOINT_QUANTS: ReadonlySet<string> = new Set\(\[\s*"compressed-tensors",\s*"fbgemm_fp8",\s*\]\)/,
  );
  assert.match(
    picker,
    /cachedIdFor\(r\.id\) !== null \|\|\s*runsCheckpointQuant\(r\) \|\|/,
  );
  assert.equal(
    picker.match(/runsCheckpointQuant\(\{ id \}\) \|\| !\/-FP8/g)?.length,
    2,
  );
  assert.match(
    picker,
    /cachedIdFor\(id\) !== null \|\|\s*runsCheckpointQuant\(\{ id \}\) \|\|[\s\S]{0,120}?searchRowFits\(\{\s*id\b/,
  );
  // Task pages (images, audio) keep their own formats.
  assert.match(
    picker,
    /\(r: \{ id: string; quantMethod\?: string; isGguf\?: boolean \}\) =>\s*!task &&/,
  );
});

test("a capable Recommended channel query drops the GGUF-only tag", async () => {
  const page = await readSrcAsync("features/hub/hub-page.tsx");
  assert.match(
    page,
    /effectiveDiscoverFormat === "recommended" &&\s*\(checkpointQuantFormats\.length > 0 \|\| servesMlx \|\| loadsCpuCheckpoints\)/,
  );
  assert.match(
    page,
    /tags: widenRecommendedChannel\s*\?\s*withoutGgufTag\(liveListChannel\.tags\)\s*:\s*liveListChannel\.tags/,
  );
});

test("on a Mac, the chat picker skips FP8 / NVFP4 / GPTQ / AWQ checkpoints but keeps MLX and plain safetensors", async () => {
  const { isRecommendableFormat } = await import(
    "../src/features/model-picker/components/model-selector/recommended-fit.ts"
  );
  for (const id of [
    "unsloth/Mistral-Large-4-1T-A52B-NVFP4",
    "unsloth/Mistral-Large-4-1T-A52B-FP8",
    "org/Llama-4-GPTQ-Int4",
    "org/Qwen3-32B-AWQ",
  ]) {
    assert.equal(isRecommendableFormat(id, false, true), false, id);
  }
  assert.equal(
    isRecommendableFormat("unsloth/Qwen3-8B", false, true, "fp8"),
    false,
  );
  for (const id of [
    "unsloth/Qwen3-8B",
    "mlx-community/Qwen3-8B-4bit",
    "unsloth/Qwen3-8B-FP8-mlx",
    "unsloth/Qwen3-8B-GGUF",
  ]) {
    assert.equal(isRecommendableFormat(id, false, true), true, id);
  }
  assert.equal(isRecommendableFormat("unsloth/Qwen3-8B", false, false), false);
  assert.equal(isRecommendableFormat("unsloth/Qwen3-8B-GGUF", false, false), true);
});

test("an EXL3 checkpoint is recommended only where the host reports an engine for it", () => {
  const named = {
    id: "UnstableLlama/Qwen3.5-4B-exl3-4.00bpw",
    isGguf: false,
  };
  const tagged = { id: "someone/tiny-model", isGguf: false, quantMethod: "exl3" };
  assert.equal(checkpointQuantFormat(named), "exl3");
  assert.equal(checkpointQuantFormat(tagged), "exl3");
  assert.equal(
    checkpointQuantFormat({ id: "async0x42/Qwen3-0.6B-exl3_4.0bpw", isGguf: false }),
    "exl3",
  );
  assert.equal(matchesRecommended(named, ["exl3"]), true);
  assert.equal(matchesRecommended(named, ["fp8"]), false);
  assert.equal(matchesRecommended(named, []), false);
});

test("Recommended keeps a format only where the host runs it, MLX included", () => {
  const mlx = { id: "unsloth/Qwen3.6-27B-UD-MLX-4bit", isGguf: false };
  const cardTaggedMlx = {
    id: "unsloth/gemma-4-E4B-it-8bit",
    isGguf: false,
    libraryName: "mlx",
  };
  assert.equal(runsRecommendedFormat(mlx, [], true), true);
  assert.equal(runsRecommendedFormat(cardTaggedMlx, [], true), true);
  assert.equal(runsRecommendedFormat(mlx, ["fp8", "nvfp4"], false), false);
  const mlxNvfp4 = { id: "unsloth/Qwen3.6-27B-UD-MLX-NVFP4", isGguf: false };
  assert.equal(runsRecommendedFormat(mlxNvfp4, ["nvfp4"], false), false);
  assert.equal(runsRecommendedFormat(mlxNvfp4, [], true), true);
  assert.equal(
    runsRecommendedFormat({ ...gguf, tags: ["gguf", "mlx"] }, [], false),
    true,
  );
  assert.equal(runsRecommendedFormat(fp8, ["fp8"], false), true);
  assert.equal(runsRecommendedFormat(fp8, [], true), false);
  const nvfp4 = { id: "unsloth/Qwen3.6-27B-NVFP4", isGguf: false };
  assert.equal(runsRecommendedFormat(nvfp4, ["fp8"], false), false);
  assert.equal(runsRecommendedFormat(nvfp4, ["fp8", "nvfp4"], false), true);
});

test("the Hub widens Recommended on an MLX host and passes it to the rule", async () => {
  const page = await readSrcAsync("features/hub/hub-page.tsx");
  assert.match(
    page,
    /const servesMlx = usePlatformStore\(\(s\) =>\s*isServedByMlx\(false, s\.deviceType, s\.chatOnlyReason, s\.mlxInference\),?\s*\);/,
  );
  assert.match(
    page,
    /isDiffusionRow\(row\) \? diffusionQuantFormats : checkpointQuantFormats,\s*servesMlx,/,
  );
  const picker = await readSrcAsync(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /matchesRecommendedBrowse\(\s*r,\s*quantFormats,\s*!hubQuery,\s*servesMlx,\s*loadsCpuCheckpoints,?\s*\)/,
  );
});

test("the chat picker's Discover All lists GGUF and MLX, and FP8 / NVFP4 with vLLM or SGLang", async () => {
  const picker = await readSrcAsync(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /\(formatFilter !== "all" \|\|\s*Boolean\(hubQuery\) \|\|\s*r\.isGguf \|\|\s*isMlxId\(r\.id, hasMlxCardTag\(r\)\) \|\|\s*\(checkpointEngine &&\s*FP8_NVFP4\.has\(checkpointQuantFormat\(r\) \?\? ""\)\)\)/,
  );
  assert.match(picker, /const checkpointEngine = useCheckpointEngineInstalled\(open\);/);
  const engines = await readSrcAsync(
    "features/model-picker/hooks/use-vllm-available.ts",
  );
  assert.match(
    engines,
    /\(engine\.engine === "vllm" \|\| engine\.engine === "sglang"\) &&\s*engine\.installed &&\s*engine\.unsupported_reason === null/,
  );
  assert.match(engines, /enabled \? subscribe : noSubscription/);
});

test("a CPU PyTorch install is recommended BF16 and bitsandbytes checkpoints, nothing GPU-only", async () => {
  const bf16 = { id: "unsloth/Qwen4-35B-A3B", isGguf: false };
  const bnb = { id: "unsloth/Inkling-2-Mini-unsloth-bnb-4bit", isGguf: false };
  const bnbByConfig = { id: "unsloth/some-model", isGguf: false, quantMethod: "bitsandbytes" };
  assert.equal(loadsOnTorchCpu(bf16), true);
  assert.equal(loadsOnTorchCpu(bnb), true);
  assert.equal(loadsOnTorchCpu(bnbByConfig), true);
  for (const id of [
    "unsloth/Qwen3.6-27B-FP8",
    "unsloth/Qwen3.6-27B-NVFP4",
    "org/Llama-3-8B-GPTQ",
    "org/Llama-3-8B-AWQ",
    "org/gpt-oss-20b-MXFP4",
  ]) {
    assert.equal(loadsOnTorchCpu({ id, isGguf: false }), false, id);
  }
  assert.equal(runsRecommendedFormat(bf16, [], false), false);
  assert.equal(runsRecommendedFormat(bf16, [], false, true), true);
  assert.equal(runsRecommendedFormat(bnb, [], false, true), true);
  const mlx = { id: "unsloth/Qwen3.6-27B-UD-MLX-4bit", isGguf: false };
  assert.equal(runsRecommendedFormat(mlx, [], false, true), false);
  const page = await readSrcAsync("features/hub/hub-page.tsx");
  assert.match(
    page,
    /const loadsCpuCheckpoints = usePlatformStore\(\(s\) => s\.isCpuTrainingHost\(\)\);/,
  );
});

test("the picker's MLX filter lists MLX where it cannot run, and picking one downloads it with a note", async () => {
  const picker = await readSrcAsync(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const mlxAnyway = \(r: [^=]*\) =>\s*formatFilter === "mlx" &&\s*!servesMlx &&\s*!r\.isGguf &&\s*isMlxId\(r\.id, hasMlxCardTag\(r\)\) &&\s*matchesRecommendedBrowse\(r, quantFormats, !hubQuery, true\);/,
  );
  assert.match(picker, /\)\)\)\) \|\|\s*mlxAnyway\(r\)\) &&/);
  assert.match(
    picker,
    /const pick = async \(row: Row\) => \{\s*if \(!source\) \{\s*return;\s*\}\s*if \(row\.format === "mlx" && !servesMlx\) \{\s*downloadUnloadableMlx\(row\);\s*return;\s*\}/,
  );
  assert.match(
    picker,
    /requestStart\(\{\s*kind: "model",\s*repoId: row\.id,\s*variant: null,[\s\S]{0,120}callerToast: \{\s*title: t\("composerModelPicker\.toasts\.downloading", \{ model: row\.label \}\),\s*description: note,\s*\}/,
  );
  assert.doesNotMatch(picker, /This model needs a Mac/);
  assert.match(
    picker,
    /const downloads =\s*\(row\.kind === "hub" && !row\.onDevice\) \|\|\s*\(row\.kind === "cached" && row\.partial === true\);\s*if \(!downloads\) \{\s*toast\.info/,
  );
});

test("Recommended's like thresholds weigh ModelScope's lower counts up to Hugging Face's", async () => {
  const { setHfEndpoints, resetHfEndpoints } = await import("../src/lib/hf-endpoint.ts");
  const { recommendedLikes } = await import("../src/features/hub/lib/format-filters.ts");
  const checkpoint = { id: "unsloth/Qwen3.6-27B-FP8", isGguf: false, likes: 6 };
  try {
    assert.equal(recommendedLikes(6), 6);
    assert.equal(hasRecommendedCheckpointLikes(checkpoint), false);
    setHfEndpoints("http://127.0.0.1:1/api/hub/modelscope", null, "modelscope");
    assert.equal(recommendedLikes(6), 48);
    assert.equal(recommendedLikes(undefined), 0);
    assert.equal(hasRecommendedCheckpointLikes(checkpoint), true);
    assert.equal(hasRecommendedCheckpointLikes({ ...checkpoint, likes: 1 }), false);
  } finally {
    resetHfEndpoints();
  }
});
