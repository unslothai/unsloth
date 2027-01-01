// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { AudioCatalogRow } from "../src/features/audio/audio-catalog-rows.ts";
import type { SelectedModelView } from "../src/features/hub/types.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { catalogById } = await import("../src/features/audio/audio-catalog-rows.ts");
const { audioCppResults, resultServesTool, withAudioFacts } =
  await import("../src/features/hub/lib/audio-cpp-models.ts");
const { matchesRange } = await import("../src/features/hub/lib/model-search-filters.ts");
const { hubAudioRunRefused, hubModelRunsOnAudioPage } =
  await import("../src/features/hub/lib/model-run-selection.ts");

const REPO = "audio-cpp/audio.cpp-gguf";
const row = (id: string, tools: string[], over: Partial<AudioCatalogRow> = {}): AudioCatalogRow => ({
  id,
  repo_id: id.startsWith(REPO) ? REPO : id,
  folder: id.startsWith(REPO) ? id.slice(REPO.length + 1) : "",
  source: id.startsWith(REPO) ? "umbrella" : "community",
  display_name: id.split("/").at(-1)?.replace(/-GGUF$/, "") ?? id,
  family: null,
  task: "tts",
  workflows: tools,
  tools: Object.fromEntries(tools.map((tool) => [tool, "Q8_0"])),
  description: null,
  languages: null,
  status: null,
  size_bytes: 1_000_000_000,
  downloaded: false,
  unsupported_reason: tools.length > 0 ? null : "Unsloth cannot run this model family yet.",
  ...over,
});

const KOKORO = row(`${REPO}/Kokoro-82M-GGUF`, ["speak"], { description: "Small and quick." });
const DEMUCS = row(`${REPO}/HTDemucs-GGUF`, ["separate"], { task: "sep" });
const DENOISE = row(`${REPO}/MossFormer2-GGUF`, ["clean"], { task: "sep" });
const REFUSED = row(`${REPO}/Broken-GGUF`, []);
const DRAMA = row("Jmica/Drama-3-GGUF", ["speak", "clone"], { downloads: 348, likes: 12 });
const LISTED = [KOKORO, DEMUCS, DENOISE, REFUSED];
const CATALOG = catalogById([...LISTED, DRAMA]);
const ids = (rows: readonly { id: string }[]) => rows.map(({ id }) => id);

test("Separate keeps only matching Hub models as the parameter limit changes", () => {
  const small = row("example/small-GGUF", ["separate"], { task: "sep" });
  const large = row("example/large-GGUF", ["separate"], { task: "sep" });
  const clean = row("example/clean-GGUF", ["clean"], { task: "sep" });
  const catalog = catalogById([small, large, clean]);
  const results = [small, large, clean].map(({ id }) => ({
    id,
    pipelineTag: "audio-to-audio",
    totalParams: id === large.id ? 8e9 : 2e9,
  }));
  const visible = (max?: number) =>
    ids(
      results.filter(
        (result) =>
          matchesRange(result.totalParams, undefined, max) &&
          resultServesTool(result, "separate", catalog),
      ),
    );
  assert.deepEqual(visible(12e9), [small.id, large.id]);
  assert.deepEqual(visible(6e9), [small.id]);
  assert.deepEqual(visible(), [small.id, large.id]);
});

test("Discover lists audio.cpp's models by name, by tool, and never one Unsloth cannot run", () => {
  const all = { query: "", tool: null };
  assert.deepEqual(ids(audioCppResults(LISTED, [], all)), ids([KOKORO, DEMUCS, DENOISE]));
  assert.deepEqual(ids(audioCppResults(LISTED, [DRAMA], all)).at(-1), DRAMA.id);
  assert.deepEqual(ids(audioCppResults(LISTED, [], { query: "kokoro", tool: null })), [KOKORO.id]);
  assert.deepEqual(ids(audioCppResults(LISTED, [DRAMA], { query: "", tool: "separate" })), [DEMUCS.id]);
  assert.deepEqual(ids(audioCppResults(LISTED, [DRAMA], { query: "", tool: "clean" })), [DENOISE.id]);
  assert.deepEqual(ids(audioCppResults(LISTED, [DRAMA, DRAMA], { query: "voices", tool: null })), [DRAMA.id]);
});

const view = (id: string, over: Partial<SelectedModelView> = {}) =>
  ({ id, hubRepoId: id, isGguf: true, isDownloaded: false, runtimeCanChat: false, ...over }) as SelectedModelView;

test("the Hub page says what a model serves, or why it cannot run", () => {
  const kokoro = withAudioFacts(view(KOKORO.id), null, CATALOG);
  assert.deepEqual([kokoro.audioTools, kokoro.audioUnsupported, kokoro.audioAbout], [["speak"], null, "Small and quick."]);
  assert.ok(hubModelRunsOnAudioPage(kokoro, "text-to-speech"));
  assert.ok(!hubAudioRunRefused(kokoro, "text-to-speech"));

  const refused = withAudioFacts(view(REFUSED.id), null, CATALOG);
  assert.equal(refused.audioUnsupported, REFUSED.unsupported_reason);
  assert.ok(!hubModelRunsOnAudioPage(refused, "text-to-speech"));
  assert.ok(hubAudioRunRefused(refused, "text-to-speech"));

  const here = withAudioFacts(view(REFUSED.id, { isDownloaded: true }), ["clone"], CATALOG);
  assert.deepEqual([here.audioTools, here.audioUnsupported], [["clone"], null]);

  const other = view("unsloth/Qwen3-8B-GGUF", { runtimeCanChat: true });
  assert.equal(withAudioFacts(other, null, CATALOG), other);
});
