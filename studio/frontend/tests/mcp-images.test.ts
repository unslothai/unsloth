// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  DECODE_FAILURE_ALLOWANCE,
  MAX_MODEL_IMAGES,
  MAX_TOTAL_MCP_IMAGES,
  MAX_MCP_IMAGE_MIME_CHARS,
  MAX_TOTAL_MCP_IMAGE_CHARS,
  MCP_IMAGE_TRIM_STEP,
  planMcpImageBound,
  sniffedUndecodable,
  steppedKeep,
  MCP_IMAGES_MARKER,
  boundMcpImageEnvelopes,
  mcpImagesEnvelope,
  isImageToolName,
  splitMcpImages,
  stripMcpImageEnvelopes,
} from "../src/features/chat/api/mcp-images.ts";
import { providerModelTakesMcpImages } from "../src/features/chat/external-providers.ts";
import {
  clearProviderModelCatalog,
  setProviderModelCatalog,
} from "../src/features/chat/model-catalog.ts";
import { localToolExchangeIndexes } from "../src/features/chat/codex-reasoning.ts";
import { isMcpToolName } from "../src/features/chat/utils/mcp-tool-name.ts";

const IMAGES = [{ data: "QUJD", mimeType: "image/png" }];
const RESULT = `[1 image returned]${mcpImagesEnvelope(IMAGES)}`;

const adapter = readFileSync(
  new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
  "utf8",
);

test("a valid envelope splits into the text and its images", () => {
  assert.deepEqual(splitMcpImages(RESULT), {
    text: "[1 image returned]",
    images: IMAGES,
  });
});

test("text that only mentions the marker is left whole", () => {
  const result = `the marker is${MCP_IMAGES_MARKER} and nothing follows`;
  assert.deepEqual(splitMcpImages(result), { text: result, images: [] });
});

test("an envelope that is not an image array is left whole", () => {
  const result = `log${MCP_IMAGES_MARKER}["not", "image", "dicts"]`;
  assert.deepEqual(splitMcpImages(result), { text: result, images: [] });
});

test("an unparseable envelope is left whole", () => {
  const result = `log${MCP_IMAGES_MARKER}{oops`;
  assert.deepEqual(splitMcpImages(result), { text: result, images: [] });
});

test("replaying a tool result re-attaches its images for the backend", () => {
  assert.match(adapter, /content \+= mcpImagesEnvelope\(result\.images\);/);
});

test("only an image tool call carries the privileged envelope", () => {
  // Without the provenance gate a client tool's images would become model input.
  assert.equal(isMcpToolName("mcp__fs__read_media_file"), true);
  assert.equal(isMcpToolName("render_chart"), false);
  assert.equal(isMcpToolName(undefined), false);
  assert.match(
    adapter,
    /if \(isMcpImageToolResult\(result\) && isImageToolName\(tc\.toolName, importedFrom\)\) \{\n\s*content \+= mcpImagesEnvelope\(result\.images\);/,
  );
  // The wrapper branch is not gated, or JSON.stringify replays base64 as prompt text.
  assert.match(adapter, /^\s*isMcpImageToolResult\(result\) \|\|$/m);
});

test("an imported Claude Code Read or Pi read image replays to the model, a live one does not", () => {
  assert.equal(isImageToolName("Read", "claude"), true);
  assert.equal(isImageToolName("Read"), false);
  assert.equal(isImageToolName("Read", "codex"), false);
  assert.equal(isImageToolName("read_file", "claude"), false);
  assert.equal(isImageToolName("read", "pi"), true);
  assert.equal(isImageToolName("read"), false);
  assert.equal(isImageToolName("read", "claude"), false);
  assert.match(adapter, /serializeToolResultPart\(toolPart, messageImportedFrom\(message\)\)/);
  assert.match(
    adapter,
    /!isImageToolName\(tc\.toolName, messageImportedFrom\(message\)\)\) return;/,
  );
});

const shot = (n: number, name = "mcp__fs__screenshot") => ({
  role: "tool",
  name,
  content:
    `[3 images returned]` +
    mcpImagesEnvelope([
      { data: `A${n}`, mimeType: "image/png" },
      { data: `B${n}`, mimeType: "image/png" },
      { data: `C${n}`, mimeType: "image/png" },
    ]),
});

const countImages = (messages: { content?: unknown }[]) =>
  messages.reduce(
    (n, m) =>
      n +
      (typeof m.content === "string"
        ? splitMcpImages(m.content).images.length
        : 0),
    0,
  );

test("history is bounded before it is uploaded, not after", () => {
  // The backend cap runs after parsing, so it cannot bound transport.
  const messages = [0, 1, 2, 3, 4].map((n) => shot(n));

  const bounded = boundMcpImageEnvelopes(messages);

  assert.equal(countImages(messages), 15);
  assert.ok(countImages(bounded) < countImages(messages), "nothing was bounded");
  assert.ok(
    countImages(bounded) <= MAX_TOTAL_MCP_IMAGES + DECODE_FAILURE_ALLOWANCE,
    `uploaded ${countImages(bounded)} candidates`,
  );
  assert.equal(splitMcpImages(bounded[0].content).images.length, 0);
});

test("the newest pictures are the ones kept", () => {
  const bounded = boundMcpImageEnvelopes([0, 1, 2, 3, 4].map((n) => shot(n)));

  assert.equal(splitMcpImages(bounded[4].content).images.length, 3);
  assert.equal(splitMcpImages(bounded[0].content).images.length, 0);
  assert.match(bounded[0].content, /^\[3 images returned\]$/);
});

test("a conversation inside the budget is left byte-identical", () => {
  const messages = [0, 1].map((n) => shot(n));

  assert.deepEqual(boundMcpImageEnvelopes(messages), messages);
});

test("a non-MCP tool result keeps its text and loses only the envelope", () => {
  const message = {
    role: "tool",
    name: "read_file",
    content: "plain text" + mcpImagesEnvelope([{ data: "QUJD", mimeType: "image/png" }]),
  };

  const [bounded] = boundMcpImageEnvelopes([message]);

  assert.equal(bounded.content, "plain text");
  assert.equal(bounded.name, "read_file");
});

const shotOf = (n: string, count: number) => ({
  role: "tool",
  name: "mcp__fs__screenshot",
  content:
    `[${count} images returned]` +
    mcpImagesEnvelope(
      Array.from({ length: count }, (_, i) => ({
        data: `${n}${i}`,
        mimeType: "image/png",
      })),
    ),
});

test("a fat newest result does not evict older usable images", () => {
  const bounded = boundMcpImageEnvelopes([shotOf("old", 4), shotOf("new", 8)]);

  assert.equal(splitMcpImages(bounded[0].content).images.length, 4);
});

test("no single result uploads more than the backend could ever decode", () => {
  // The backend counts successful decodes, which this side cannot predict.
  const bounded = boundMcpImageEnvelopes([shotOf("only", 12)]);

  assert.equal(
    splitMcpImages(bounded[0].content).images.length,
    MAX_MODEL_IMAGES + DECODE_FAILURE_ALLOWANCE,
  );
});

test("candidates survive the transport bound for the backend to decode", () => {
  const bounded = boundMcpImageEnvelopes([shotOf("a", 8)]);

  assert.equal(
    splitMcpImages(bounded[0].content).images.length,
    MAX_MODEL_IMAGES + DECODE_FAILURE_ALLOWANCE,
  );
});

test("the spare candidates do not evict an older result", () => {
  const bounded = boundMcpImageEnvelopes([shotOf("old", 4), shotOf("new", 8)]);

  assert.equal(splitMcpImages(bounded[0].content).images.length, 4);
});

test("a partly-spent budget still leaves an older result its decode spares", () => {
  const bounded = boundMcpImageEnvelopes([shotOf("old", 8), shotOf("new", 1)]);

  assert.equal(
    splitMcpImages(bounded[0].content).images.length,
    MAX_MODEL_IMAGES + DECODE_FAILURE_ALLOWANCE,
  );
  assert.equal(splitMcpImages(bounded[1].content).images.length, 1);
});

test("the decode-failure allowance survives an undecodable newest result", () => {
  const undecodable = Array.from({ length: 4 }, (_, i) => ({
    data: `SVG${i}`,
    mimeType: "image/svg+xml",
  }));
  const valid = (tag: string) =>
    Array.from({ length: 4 }, (_, i) => ({ data: `${tag}${i}`, mimeType: "image/png" }));

  const messages = [
    { role: "tool", name: "mcp__s__a", content: "oldest" + mcpImagesEnvelope(valid("A")) },
    { role: "tool", name: "mcp__s__b", content: "middle" + mcpImagesEnvelope(valid("B")) },
    { role: "tool", name: "mcp__s__c", content: "newest" + mcpImagesEnvelope(undecodable) },
  ];

  const bounded = boundMcpImageEnvelopes(messages);
  const kept = bounded.map((m) => splitMcpImages(m.content as string).images);

  assert.equal(kept[2].length, 4, "the newest result is kept as candidates");
  assert.equal(kept[1].length, 4, "the middle result keeps its four real pictures");
  assert.equal(
    kept[0].length,
    4,
    "the oldest result still ships candidates on the shared allowance",
  );

  const total = kept.reduce((n, images) => n + images.length, 0);
  assert.ok(
    total <= MAX_TOTAL_MCP_IMAGES + DECODE_FAILURE_ALLOWANCE,
    `bounded: ${total} candidates uploaded`,
  );
});

test("a replayed history is bounded by bytes, not only by image count", () => {
  // One result may carry 12M chars of base64, so a size bound is also needed.
  const huge = "A".repeat(4_000_000);
  const messages = Array.from({ length: 6 }, (_, i) => ({
    role: "tool",
    name: `mcp__s__shot${i}`,
    content:
      `result ${i}` +
      mcpImagesEnvelope([{ data: huge, mimeType: "image/png" }]),
  }));

  const bounded = boundMcpImageEnvelopes(messages);
  const kept = bounded.flatMap((m) => splitMcpImages(m.content as string).images);
  const chars = kept.reduce((n, image) => n + image.data.length, 0);

  assert.ok(
    chars <= MAX_TOTAL_MCP_IMAGE_CHARS,
    `${chars} characters uploaded against a budget of ${MAX_TOTAL_MCP_IMAGE_CHARS}`,
  );
  assert.ok(kept.length > 0, "the budget must not starve the newest result");
  const newest = splitMcpImages(bounded[5].content as string).images;
  assert.equal(newest.length, 1, "the newest result keeps its picture");
  assert.equal(
    splitMcpImages(bounded[0].content as string).images.length,
    0,
    "the oldest gives its bytes up first",
  );
});

test("an ordinary conversation is untouched by the byte budget", () => {
  const small = "B".repeat(2048);
  const messages = Array.from({ length: 2 }, (_, i) => ({
    role: "tool",
    name: `mcp__s__shot${i}`,
    content: `r${i}` + mcpImagesEnvelope([{ data: small, mimeType: "image/png" }]),
  }));

  const bounded = boundMcpImageEnvelopes(messages);

  assert.deepEqual(bounded, messages, "nothing was rewritten");
});

test("an oversized replay image is skipped, not the rest of its result", () => {
  const newest = "N".repeat(9_000_000);
  const oversized = "X".repeat(5_000_000);
  const small = (tag: string) => tag.repeat(900_000);

  const messages = [
    {
      role: "tool",
      name: "mcp__s__old",
      content:
        "old" +
        mcpImagesEnvelope([
          { data: oversized, mimeType: "image/png" },
          { data: small("a"), mimeType: "image/png" },
          { data: small("b"), mimeType: "image/png" },
        ]),
    },
    { role: "tool", name: "mcp__s__new", content: "new" + mcpImagesEnvelope([{ data: newest, mimeType: "image/png" }]) },
  ];

  const bounded = boundMcpImageEnvelopes(messages);
  const older = splitMcpImages(bounded[0].content as string).images;

  assert.ok(
    !older.some((image) => image.data === oversized),
    "the oversized candidate should not fit",
  );
  assert.equal(older.length, 2, "the two that DO fit must survive it");
  const chars = bounded
    .flatMap((m) => splitMcpImages(m.content as string).images)
    .reduce((n, image) => n + image.data.length, 0);
  assert.ok(chars <= MAX_TOTAL_MCP_IMAGE_CHARS, `${chars} characters uploaded`);
});

test("a bounded envelope records how many the tool returned", () => {
  const images = Array.from({ length: 20 }, (_, i) => ({ data: `IMG${i}`, mimeType: "image/png" }));
  const [bounded] = boundMcpImageEnvelopes([
    { role: "tool", name: "mcp__s__shot", content: "r" + mcpImagesEnvelope(images) },
  ]);
  const kept = splitMcpImages(bounded.content as string).images;
  assert.ok(kept.length < 20, "the bound must actually have cut");
  assert.equal(kept[0].returned, 20, "the original count survives on the first entry");
});

test("a named non-MCP result has its envelope stripped, not re-uploaded", () => {
  const huge = "Z".repeat(3_000_000);
  const [bounded] = boundMcpImageEnvelopes([
    { role: "tool", name: "read_file", content: "here" + mcpImagesEnvelope([{ data: huge, mimeType: "image/png" }]) },
  ]);
  assert.equal(bounded.content, "here");
});

test("a text-only target is sent no envelopes at all", () => {
  const messages = [
    { role: "user", content: "what did it show" },
    {
      role: "tool",
      name: "mcp__s__shot",
      content: "[1 image returned]" + mcpImagesEnvelope([{ data: "A".repeat(50_000), mimeType: "image/png" }]),
    },
    { role: "tool", name: "read_file", content: "plain" },
  ];

  const stripped = stripMcpImageEnvelopes(messages);

  assert.equal(stripped[1].content, "[1 image returned]");
  assert.equal(stripped[0], messages[0], "non-tool messages are the same object");
  assert.equal(stripped[2], messages[2], "a tool result with no envelope is untouched");
});

const round = (n: number, results = 1, perResult = 3) => [
  { role: "assistant", content: `call ${n}` },
  ...Array.from({ length: results }, (_, k) => ({
    role: "tool",
    name: "mcp__fs__screenshot",
    content:
      `[${perResult} images returned]` +
      mcpImagesEnvelope(
        Array.from({ length: perResult }, (_, m) => ({
          data: `R${n}K${k}M${m}`,
          mimeType: "image/png",
        })),
      ),
  })),
  { role: "assistant", content: `answer ${n}` },
];

const imagesPerToolResult = (messages: { role?: string; content?: unknown }[]) =>
  messages
    .filter((m) => m.role === "tool" && typeof m.content === "string")
    .map((m) => splitMcpImages(m.content as string).images.length);

test("a marker target is charged one picture per round, so every round keeps one", () => {
  // Eight rounds of three: the backend's local path replays one per round.
  const messages = Array.from({ length: 8 }, (_, n) => round(n)).flat();

  const parts = imagesPerToolResult(boundMcpImageEnvelopes(messages));
  assert.ok(parts.some((n) => n === 0), `default still strips old rounds: ${parts}`);

  const markers = imagesPerToolResult(
    boundMcpImageEnvelopes(messages, { localMarkers: true }),
  );
  assert.equal(markers.length, 8);
  assert.ok(markers.every((n) => n >= 1), `every round keeps a candidate: ${markers}`);
  // Spares ride with the newest rounds only; the rest carry exactly their one.
  assert.equal(markers[markers.length - 1], 3);
  assert.equal(markers[0], 1);
});

test("consecutive results are one batch on a marker target and share one charge", () => {
  const messages = Array.from({ length: 8 }, (_, n) => round(n, 3, 2)).flat();

  const markers = imagesPerToolResult(
    boundMcpImageEnvelopes(messages, { localMarkers: true }),
  );
  assert.equal(markers.length, 24);
  for (let n = 0; n < 8; n++) {
    const batch = markers.slice(n * 3, n * 3 + 3);
    assert.ok(batch.some((k) => k >= 1), `round ${n} keeps a candidate: ${batch}`);
  }
});

test("the send path bounds the run's own results before serializing them", () => {
  assert.match(
    adapter,
    /const mcpImagesLocalMarkers =\n\s*!isExternalRequest &&\n\s*runtime\.models\.find\(\(model\) => model\.id === runtime\.params\.checkpoint\)\n\s*\?\.isGguf === false;/,
  );
  assert.match(
    adapter,
    /const messages = boundMcpImageResults\(historyMessages, \{\n\s*readsImages: targetReadsImages,\n\s*localMarkers: mcpImagesLocalMarkers,\n\s*uncapped: !isExternalRequest && compactingLlamaCppChat\(runtime\),\n\s*\}\);\n\s*const replayReasoning = [\s\S]*?;\n\s*const survivingMessages = pruneOutboundHistory\(messages, replayReasoning\);/,
  );
  assert.doesNotMatch(adapter, /boundMcpImageEnvelopes\(outboundMessages/);
  assert.doesNotMatch(adapter, /stripMcpImageEnvelopes\(outboundMessages/);
});

test("the upload gate is the backend's external MCP gate, not provider-level vision", () => {
  // The backend sends no images to unknown models in mixed catalogs.
  assert.equal(providerModelTakesMcpImages("openrouter", "some/unknown-model"), false);
  assert.equal(providerModelTakesMcpImages("openrouter", "anthropic/claude-sonnet-4.6"), true);
  assert.equal(providerModelTakesMcpImages("openrouter", "~anthropic/claude-sonnet-4.6"), true);
  assert.equal(providerModelTakesMcpImages("openrouter", "deepseek/deepseek-chat"), false);
  assert.equal(providerModelTakesMcpImages("huggingface", "org/unknown"), false);
  assert.equal(providerModelTakesMcpImages("qwen", "qwen2.5-72b-instruct"), false);
  assert.equal(providerModelTakesMcpImages("qwen", "qwen3-vl-plus"), false);
  assert.equal(providerModelTakesMcpImages("qwencloud", "qwen3-vl-plus"), true);
  assert.equal(providerModelTakesMcpImages("qwencloud", "qwen3.7-max"), false);
  assert.equal(providerModelTakesMcpImages("qwencloud", "glm-5.3"), false);
  assert.equal(providerModelTakesMcpImages("zai", "glm-4.7-flashx"), false);
  // Known text-only endpoints stay a no; a vision family with a plain catalog is a yes.
  assert.equal(providerModelTakesMcpImages("mistral", "mistral-large"), false);
  assert.equal(providerModelTakesMcpImages("anthropic", "claude-x"), true);
  assert.equal(providerModelTakesMcpImages(undefined, undefined), true);
});

test("OpenRouter's own listing answers before models.dev, as on the backend", () => {
  setProviderModelCatalog("openrouter", [
    { id: "fresh/vision", input_modalities: ["text", "image"] },
    { id: "~fresh/latest", input_modalities: ["text", "image"] },
    { id: "anthropic/claude-sonnet-4.6", input_modalities: ["text"] },
    // A live entry without the field: models.dev answers, as on the backend.
    { id: "openai/gpt-5.5" },
    { id: "deepseek/deepseek-chat", input_modalities: null },
  ]);
  try {
    assert.equal(providerModelTakesMcpImages("openrouter", "fresh/vision"), true);
    assert.equal(providerModelTakesMcpImages("openrouter", "fresh/vision:free"), true);
    assert.equal(providerModelTakesMcpImages("openrouter", "~fresh/latest:nitro"), true);
    assert.equal(providerModelTakesMcpImages("openrouter", "openai/gpt-5.5"), true);
    assert.equal(providerModelTakesMcpImages("openrouter", "deepseek/deepseek-chat"), false);
    assert.equal(providerModelTakesMcpImages("openrouter", "anthropic/claude-sonnet-4.6"), false);
  } finally {
    clearProviderModelCatalog("openrouter");
  }
  assert.equal(providerModelTakesMcpImages("openrouter", "fresh/vision"), false);
});

test("both local paths read the model's vision flag, not just multimodal", () => {
  assert.match(
    adapter,
    /function localTargetReadsImages\([\s\S]*?if \(typeof activeModel\?\.isVision === "boolean"\) return activeModel\.isVision;\n\s*return state\.loadedIsMultimodal !== false;/,
  );
  assert.match(adapter, /: localTargetReadsImages\(runtime\);/);
  assert.match(
    adapter,
    /const messages = boundMcpImageResults\(rawMessages, \{\n\s*readsImages: localTargetReadsImages\(runtimeState\),/,
  );
  assert.match(
    adapter,
    /\? providerModelTakesMcpImages\(\n\s*externalProvider\?\.providerType,\n\s*externalSelection\?\.modelId,\n\s*externalProvider \?\? undefined,\n\s*\)/,
  );
});

test("an entry with an unbounded mimeType is dropped, not charged", () => {
  // A token mimeType subtype has no length bound, so it is charged too.
  const heavy = (n: number) => ({
    role: "tool",
    name: "mcp__fs__screenshot",
    content:
      "[1 image returned]" +
      mcpImagesEnvelope([
        { data: `A${n}`, mimeType: `image/${"x".repeat(MAX_MCP_IMAGE_MIME_CHARS + 1)}` },
        { data: `B${n}`, mimeType: "image/png" },
      ]),
  });
  const bounded = boundMcpImageEnvelopes([0, 1].map(heavy));
  for (const message of bounded) {
    const kept = splitMcpImages(message.content).images;
    assert.deepEqual(
      kept.map((image) => image.mimeType),
      ["image/png"],
      "the bounded-mime entry stays, the unbounded one goes",
    );
  }
});

test("a picture the live turn accepted at the limit still fits its own replay", () => {
  const messages = [
    {
      role: "tool",
      name: "mcp__fs__screenshot",
      content:
        "[1 image returned]" +
        mcpImagesEnvelope([
          { data: "A".repeat(MAX_TOTAL_MCP_IMAGE_CHARS), mimeType: "image/png" },
        ]),
    },
  ];
  const [bounded] = boundMcpImageEnvelopes(messages);
  assert.equal(splitMcpImages(bounded.content).images.length, 1);
});

test("the byte filter scans past candidates that do not fit", () => {
  const image = (tag: string, size: number) => ({ data: tag.repeat(size), mimeType: "image/png" });
  const content = "one" + mcpImagesEnvelope([image("a", 9_000_000), image("b", 5_000_000), image("c", 900_000)]);
  const [bounded] = boundMcpImageEnvelopes([{ role: "tool", name: "mcp__fs__a", content }]);
  assert.deepEqual(splitMcpImages(bounded.content).images.map((kept) => kept.data[0]), ["a", "c"]);
});

test("the planner is the bound the envelope form applies", () => {
  // Both carriers plan through one function so the bounds agree.
  const rounds = Array.from({ length: 8 }, (_, n) => round(n, 3, 2)).flat();
  const envelopes = boundMcpImageEnvelopes(rounds, { localMarkers: true });
  const viaEnvelopes = imagesPerToolResult(envelopes);
  const batches = Array.from({ length: 8 }, (_, n) =>
    rounds
      .slice(n * 5 + 1, n * 5 + 4)
      .map((m) => splitMcpImages(m.content as string).images),
  );
  const viaPlanner = planMcpImageBound(batches, { localMarkers: true })
    .flat()
    .map((kept) => kept.length);
  assert.deepEqual(viaPlanner, viaEnvelopes);
  const dropped = planMcpImageBound([[[{ data: "x", mimeType: "image/png" }]], [[Array.from({ length: 12 }, (_, i) => ({ data: `${i}`, mimeType: "image/png" }))].flat()]]);
  assert.equal(dropped[0][0].length, 1);
});

test("a message's results are batched by replay exchange, not as one block", () => {
  // Local rounds share one assistant message but serialize as separate exchanges.
  type P = { round: number | null; flush: boolean };
  const parts: P[] = [
    { round: 0, flush: false },
    { round: 0, flush: false },
    { round: 1, flush: false },
    { round: 2, flush: false },
    { round: null, flush: true },
    { round: null, flush: true },
  ];
  const indexes = localToolExchangeIndexes(
    parts,
    (p) => p.round,
    (p) => p.flush,
  );
  assert.deepEqual(indexes, [0, 0, 1, 2, 3, 4]);
  assert.match(adapter, /startsNewCodexToolRound\(pendingLocalToolRoundId, localRoundId\)/);
  assert.match(adapter, /localRoundId === null && shouldFlushCompletedLocalToolPair\(toolPart\)/);
  assert.match(
    adapter,
    /localToolExchangeIndexes\(\n\s*toolParts,\n\s*\(\{ part \}\) => codexLocalToolRoundId\(getToolReplayProvenance\(part\)\),\n\s*\(\{ part \}\) => shouldFlushCompletedLocalToolPair\(part\),/,
  );
});

test("a client tool's structured result is not unwrapped as the MCP wrapper", () => {
  // Only the bare live-parser wrapper is unwrapped; other fields must survive.
  assert.match(
    adapter,
    /\(isMcpImageToolResult\(result\) &&\n\s*\(isImageToolName\(tc\.toolName\) \|\| isBareMcpImageWrapper\(result\)\)\) \|\|/,
  );
  assert.match(
    adapter,
    /export function isBareMcpImageWrapper\(val: unknown\): boolean \{\n\s*if \(!isMcpImageToolResult\(val\)\) return false;\n\s*const keys = Object\.keys\(val as object\)\.filter\(\(key\) => key !== "text" && key !== "images"\);\n\s*return keys\.length === 0;/,
  );
});


test("sandbox image viewer replays bounded images without trusting arbitrary tools", () => {
  assert.equal(isImageToolName("view_image"), true);
  assert.equal(isImageToolName("python"), false);
  assert.equal(isImageToolName("computer"), true);
  assert.equal(isImageToolName("mcp__files__image"), true);
  const messages = [
    { role: "tool", name: "view_image", content: RESULT },
    { role: "tool", name: "python", content: RESULT },
  ];
  const bounded = boundMcpImageEnvelopes(messages);
  assert.equal(splitMcpImages(bounded[0].content).images.length, 1);
  assert.equal(splitMcpImages(bounded[1].content).images.length, 0);
});

test("a browser screenshot replays to the model on a later turn, as on the backend", () => {
  assert.equal(isImageToolName("browser_screenshot"), true);
  const bounded = boundMcpImageEnvelopes([
    { role: "tool", name: "browser_screenshot", content: RESULT },
    { role: "tool", name: "browser_snapshot", content: RESULT },
  ]);
  assert.equal(splitMcpImages(bounded[0].content).images.length, 1);
  assert.equal(splitMcpImages(bounded[1].content).images.length, 0);
  // Every name the backend promotes, the frontend keeps ("Read" and "read" only for imported chats).
  const backend = readFileSync(
    new URL("../../backend/core/inference/mcp_images.py", import.meta.url),
    "utf8",
  );
  const names = /def is_image_tool[\s\S]*?return name in \(([^)]*)\)/.exec(backend)?.[1] ?? "";
  const listed = [...names.matchAll(/"([^"]+)"/g)].map((match) => match[1]);
  assert.ok(listed.includes("browser_screenshot"), listed.join(","));
  for (const name of listed) {
    const importedFrom = name === "Read" ? "claude" : name === "read" ? "pi" : undefined;
    assert.equal(isImageToolName(name, importedFrom), true, name);
  }
});

test("steppedKeep drops a step at a time, like the backend's stepped_keep", () => {
  const keep = Array.from({ length: 18 }, (_, n) => steppedKeep(n, 8, 4));
  assert.deepEqual(keep, [0, 1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8, 5]);
});

test("a screenshot chain uploads a count the backend cuts where its tool loop did (#18231)", () => {
  for (let calls = 1; calls <= 40; calls++) {
    const chain = Array.from({ length: calls }, (_, i) => [
      { role: "assistant", content: "" },
      {
        role: "tool",
        name: "computer",
        content: `ok${i}` + mcpImagesEnvelope([{ data: `s${i}`, mimeType: "image/jpeg" }]),
      },
    ]).flat();
    const sent = boundMcpImageEnvelopes(chain).filter(
      (m) => splitMcpImages(m.content).images.length > 0,
    );
    assert.equal(sent.length, steppedKeep(calls, MAX_TOTAL_MCP_IMAGES));
    assert.equal(sent.at(-1)?.content, chain.at(-1)?.content, "newest first");
    assert.equal(
      steppedKeep(sent.length, MAX_TOTAL_MCP_IMAGES),
      steppedKeep(calls, MAX_TOTAL_MCP_IMAGES),
      `${calls} calls`,
    );
  }
});

test("a parallel turn past the cap uploads what the backend recounts to its admitted cap", () => {
  // The backend counts min(4, images) per result and at most the cap per parallel turn.
  const recount = (messages: { content: string }[]) =>
    Math.min(
      MAX_TOTAL_MCP_IMAGES,
      messages.reduce(
        (n, m) => n + Math.min(MAX_MODEL_IMAGES, splitMcpImages(m.content).images.length),
        0,
      ),
    );
  const turn = Array.from({ length: 3 }, (_, r) => shotOf(`p${r}`, 3));
  const sent = boundMcpImageEnvelopes(turn);
  const uploaded = sent.reduce((n, m) => n + splitMcpImages(m.content).images.length, 0);

  assert.equal(recount(sent), recount(turn));
  assert.ok(uploaded <= MAX_TOTAL_MCP_IMAGES + DECODE_FAILURE_ALLOWANCE, `${uploaded}`);
});

test("large screenshots still upload the stepped count under the byte bound", () => {
  // About 1 MB of base64 each: twelve would pass the 12 MB bound, the stepped count does not.
  const chain = Array.from({ length: 16 }, (_, i) => [
    { role: "assistant", content: "" },
    {
      role: "tool",
      name: "computer",
      content: `ok${i}` + mcpImagesEnvelope([{ data: `${i}`.padEnd(1_050_000, "A"), mimeType: "image/png" }]),
    },
  ]).flat();
  const sent = boundMcpImageEnvelopes(chain).filter(
    (m) => splitMcpImages(m.content).images.length > 0,
  );
  assert.equal(sent.length, steppedKeep(16, MAX_TOTAL_MCP_IMAGES));
});

test("the non-raster sniff matches the backend's prefixes", () => {
  const b64 = (text: string) => btoa(text);
  assert.equal(sniffedUndecodable({ data: b64("<svg xmlns='x'/>"), mimeType: "image/svg+xml" }), true);
  assert.equal(sniffedUndecodable({ data: b64("  <?xml version='1.0'?>"), mimeType: "image/png" }), true);
  assert.equal(sniffedUndecodable({ data: b64("\x89PNG\r\n\x1a\n"), mimeType: "image/png" }), false);
  assert.equal(sniffedUndecodable({ data: "s0", mimeType: "image/png" }), false);
});

test("a trailing SVG result does not shift the uploaded cut", () => {
  const shots = Array.from({ length: 8 }, (_, i) => [
    { role: "assistant", content: "" },
    {
      role: "tool",
      name: "computer",
      content: `ok${i}` + mcpImagesEnvelope([{ data: `s${i}`, mimeType: "image/jpeg" }]),
    },
  ]).flat();
  const svg = { role: "tool", name: "mcp__s__x", content: "icon" + mcpImagesEnvelope([{ data: btoa("<svg/>"), mimeType: "image/svg+xml" }]) };
  const sent = boundMcpImageEnvelopes([...shots, { role: "assistant", content: "" }, svg]).filter(
    (m) => m.role === "tool" && m.name === "computer" && splitMcpImages(m.content).images.length > 0,
  );
  assert.equal(sent.length, 8);
});

test("a compacting llama.cpp chat uploads every picture its loop admitted", () => {
  for (const calls of [8, 9, 13, 40]) {
    const chain = Array.from({ length: calls }, (_, i) => [
      { role: "assistant", content: "" },
      {
        role: "tool",
        name: "computer",
        content: `ok${i}` + mcpImagesEnvelope([{ data: `s${i}`, mimeType: "image/jpeg" }]),
      },
    ]).flat();
    const sent = boundMcpImageEnvelopes(chain, { uncapped: true }).filter(
      (m) => splitMcpImages(m.content).images.length > 0,
    );
    assert.equal(sent.length, calls);
  }
});

test("the uncapped upload still honours the byte bound, newest first", () => {
  const chain = Array.from({ length: 16 }, (_, i) => [
    { role: "assistant", content: "" },
    {
      role: "tool",
      name: "computer",
      content: `ok${i}` + mcpImagesEnvelope([{ data: `${i}`.padEnd(1_050_000, "A"), mimeType: "image/png" }]),
    },
  ]).flat();
  const kept = boundMcpImageEnvelopes(chain, { uncapped: true })
    .map((m, index) => ({ index, n: splitMcpImages(m.content).images.length }))
    .filter((row) => row.n > 0);
  // The 12th picture passes the limit and leaves 5; the last 4 join them.
  assert.equal(kept.length, 9);
  assert.equal(kept.at(-1)?.index, chain.length - 1);
});

/** Which pictures are sent as a chat grows by one picture result at a time. */
function sentAsChatGrows(sizes: readonly number[], uncapped: boolean): number[][] {
  const chat = sizes.map((size, i) => [{ data: `${i}|`.padEnd(size, "A"), mimeType: "image/png" }]);
  return sizes.map((_, i) =>
    planMcpImageBound(chat.slice(0, i + 1).map((images) => [images]), { uncapped })
      .flat(2)
      .map((image) => Number(image.data.split("|")[0])),
  );
}

const cuts = (sent: number[][]) => sent.filter((ids, i) => i > 0 && ids[0] !== sent[i - 1][0]).length;

test("pictures over the size limit are dropped in steps, so most messages keep the prompt cache", () => {
  const sent = sentAsChatGrows(Array(100).fill(300_000), true);
  assert.equal(cuts(sent), 3);
  assert.equal(Math.min(...sent.slice(40).map((ids) => ids.length)), 20);
});

test("a dropped picture never comes back, whatever the sizes", () => {
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const sizes = Array.from({ length: 80 }, () => 20_000 + Math.floor(random() * 1_500_000));
  for (const uncapped of [true, false]) {
    sentAsChatGrows(sizes, uncapped).reduce((before, ids, i) => {
      assert.equal(ids.at(-1), i, "the newest picture is sent");
      assert.ok(ids[0] >= before[0], `picture ${ids[0]} came back`);
      assert.equal(ids.length, i - ids[0] + 1, "no gaps");
      assert.ok(ids.reduce((n, id) => n + sizes[id], 0) <= MAX_TOTAL_MCP_IMAGE_CHARS);
      return ids;
    });
  }
});

test("a dropped picture never comes back from a result with spare pictures", () => {
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const chat = Array.from({ length: 60 }, (_, i) =>
    Array.from({ length: i % 3 === 0 ? 5 + Math.floor(random() * 5) : 1 }, (_, k) => ({
      data: `${i}.${k}|`.padEnd(50_000 + Math.floor(random() * 900_000), "A"),
      mimeType: "image/png",
    })),
  );
  for (const uncapped of [true, false]) {
    const dropped = new Set<string>();
    let before: string[] = [];
    chat.forEach((_, i) => {
      const plan = planMcpImageBound(chat.slice(0, i + 1).map((images) => [images]), { uncapped }).flat(2);
      const ids = plan.map((image) => image.data.split("|")[0]);
      assert.deepEqual(ids.filter((id) => dropped.has(id)), [], `after result ${i}`);
      assert.ok(plan.reduce((n, image) => n + image.data.length, 0) <= MAX_TOTAL_MCP_IMAGE_CHARS);
      for (const id of before) if (!ids.includes(id)) dropped.add(id);
      before = ids;
    });
    assert.ok(dropped.size > 0);
  }
});

test("parallel calls are cut to size once, not one call at a time", () => {
  const picture = (tag: string, size: number) => ({ data: `${tag}|`.padEnd(size, "A"), mimeType: "image/png" });
  const call = (tag: string, live: number, spare: number) =>
    Array.from({ length: 8 }, (_, i) => picture(`${tag}${i}`, i < 4 ? live : spare));
  const shown = (exchanges: ReturnType<typeof picture>[][][], uncapped = true) =>
    planMcpImageBound(exchanges.flat().map((images) => [images]), { exchanges, uncapped }).map((batch) => batch[0].length);

  // The second call's spares replace the first call's large ones, so everything else fits.
  const older = Array.from({ length: 4 }, (_, i) => [[picture(`old${i}`, 500_000)]]);
  assert.deepEqual(shown([...older, [call("a", 100_000, 2_500_000), call("b", 100_000, 100_000)]]), [1, 1, 1, 1, 4, 8]);

  // Older spares go before older pictures.
  assert.deepEqual(shown([...older, [call("a", 100_000, 2_200_000)], [[picture("new", 1_000_000)]]]), [1, 1, 1, 1, 4, 1]);

  // Eight pictures fit, and a ninth that is only a spare must not push one out.
  const three = ["a", "b", "c"].map((tag) => [0, 1, 2].map((i) => picture(`${tag}${i}`, 1_400_000)));
  assert.deepEqual(shown([three]), [2, 3, 3]);
  assert.deepEqual(shown([...older, three]), [0, 0, 0, 0, 2, 3, 3]);
  assert.deepEqual(shown([three], false), [2, 3, 3]);
  // The count limit keeps 7 of these 11, and the last call's spares.
  assert.deepEqual(shown([...older.slice(1), [call("a", 100_000, 100_000)], [call("b", 100_000, 2_500_000)]], false), [0, 0, 0, 3, 8]);
});

test("a picture past the count limit takes no space from the ones that stay", () => {
  const picture = (tag: number, size: number) => ({ data: `${tag}|`.padEnd(size, "A"), mimeType: "image/png" });
  const older = [1, 2, 3].map((tag) => [[picture(tag, 1_000_000)]]);
  const parallel = [
    [picture(4, 9_500_000), picture(5, 1_200_000), picture(6, 1_200_000), picture(7, 1_200_000)],
    [picture(8, 1_200_000), picture(9, 1_200_000)],
  ];
  const exchanges = [...older, parallel];
  const sent = planMcpImageBound(exchanges.flat().map((images) => [images]), { exchanges }).flat(2);
  assert.deepEqual(sent.map((image) => Number(image.data.split("|")[0])), [5, 6, 7, 8, 9]);
});

test("large pictures keep at least the newest few that fit", () => {
  for (const ids of sentAsChatGrows(Array(20).fill(2_000_000), true).slice(6)) assert.ok(ids.length >= MCP_IMAGE_TRIM_STEP);
  for (const ids of sentAsChatGrows(Array(20).fill(4_000_000), true).slice(3)) assert.equal(ids.length, 3);
});

test("the adapter uncaps the upload only for a compacting llama.cpp chat", () => {
  assert.match(
    adapter,
    /function compactingLlamaCppChat\([\s\S]*?state\.autoCompactEnabled &&\n\s*isServedByLlamaCpp\(/,
  );
});
