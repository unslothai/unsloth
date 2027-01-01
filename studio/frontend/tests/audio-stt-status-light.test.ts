// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register, stripTypeScriptTypes } from "node:module";
import test from "node:test";

import {
  resolveSttResidency,
  sttDownloadedArtifacts,
} from "../src/features/audio/audio-page-policy.ts";
import { readSrc } from "./helpers/kit.ts";

register("./helpers/loaded-models-eject-resolver.mjs", import.meta.url);
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
const { readLoadedModels, readSttResidency } = await import(
  "../src/features/loaded-models/loaded-models-api.ts"
);

const STATUS = "/api/inference/audio/stt/status";

const adapter = readSrc("features/chat/adapters/studio-model-dictation-adapter.ts");
const start = adapter.indexOf("export async function fetchSttStatus(");
const end = adapter.indexOf("export function sttEngineStatusFor", start);
assert.ok(start >= 0 && end > start);
const asked: string[] = [];
const block = (engine: string) => ({ engine });
const answer = { transformers: block("transformers"), gguf: block("gguf") };
const { fetchSttStatus, fetchSttStatusLight } = new Function(
  "authFetch",
  "withAbort",
  "sttEngineStatusFor",
  `${stripTypeScriptTypes(adapter.slice(start, end)).replaceAll("export ", "")}
   return { fetchSttStatus, fetchSttStatusLight };`,
)(
  async (url: string) => {
    asked.push(url);
    return Response.json(answer);
  },
  (request: Promise<Response>) => request,
  (status: typeof answer, model: string, engine?: "transformers") =>
    engine || model.includes("/") ? status.transformers : status.gguf,
) as {
  fetchSttStatus: (
    refresh?: number,
    model?: string,
    signal?: AbortSignal,
    engine?: "transformers",
  ) => Promise<unknown>;
  fetchSttStatusLight: (model?: string) => Promise<unknown>;
};

test("a model that another engine serves needs no Transformers check", async () => {
  asked.length = 0;
  await fetchSttStatus(3, "small");
  assert.deepEqual(asked, [`${STATUS}?refresh=3&model=small&check_transformers=false`]);
  asked.length = 0;
  await fetchSttStatus(undefined, "small", undefined, "transformers");
  assert.deepEqual(asked, [
    `${STATUS}?model=small&check_transformers=false`,
    `${STATUS}?model=small`,
  ]);
});

test("a Transformers model and a read without a model get the check", async () => {
  asked.length = 0;
  await fetchSttStatus();
  await fetchSttStatus(3, "owner/whisper");
  await fetchSttStatusLight();
  await fetchSttStatusLight("owner/whisper");
  assert.deepEqual(asked, [
    STATUS,
    `${STATUS}?refresh=3&model=owner%2Fwhisper&check_transformers=false`,
    `${STATUS}?refresh=3&model=owner%2Fwhisper`,
    `${STATUS}?check_transformers=false`,
    `${STATUS}?model=owner%2Fwhisper&check_transformers=false`,
  ]);
});

test("the Audio page and the download rows never ask for the check", () => {
  for (const file of [
    "features/audio/hooks/use-stt-sidecar.ts",
    "features/audio/hooks/use-audio-model-slot.ts",
    "features/settings/lib/stt-download-mirror.ts",
  ]) {
    const source = readSrc(file);
    assert.match(source, /await fetchSttStatusLight\(/, file);
    assert.doesNotMatch(source, /fetchSttStatus\b/, file);
    // Light reads leave `available` null: never read it here.
    assert.doesNotMatch(source, /(?:status|stt|engineStatus|block|Block)\??\.available/, file);
  }
});

test("callers that act on whether Transformers works keep the full read", () => {
  for (const file of [
    "features/settings/tabs/voice-tab.tsx",
    "features/chat/hooks/use-chat-audio-upload.ts",
    "features/chat/adapters/studio-dictation-adapter.tsx",
  ]) {
    assert.match(readSrc(file), /await fetchSttStatus\(/, file);
    assert.doesNotMatch(readSrc(file), /fetchSttStatusLight/, file);
  }
});

test("the loaded models card asks for residency only", async (t) => {
  t.after(() => setAuthFetchHandler(null));
  const urls: string[] = [];
  setAuthFetchHandler((url: string) => {
    if (url.startsWith(STATUS)) urls.push(url);
    return Response.json({
      available: null,
      transformers: { available: null, loaded_model: "small", device: "cpu" },
    });
  });
  const { entries } = await readLoadedModels();
  assert.equal(entries.find((entry) => entry.source === "stt")?.name, "small");
  await readSttResidency();
  assert.deepEqual(urls, Array(2).fill(`${STATUS}?check_transformers=false&resident_only=true`));
});

test("an unchecked Transformers gives the page the same downloads and loaded model", () => {
  const block = (model: string | null, downloaded: string[]) => ({
    loaded_model: model,
    loading: false,
    downloaded_models: downloaded,
  });
  for (const gguf of [true, false]) {
    for (const engine of ["transformers", "gguf", "mtmd", "audiocpp", null] as const) {
      const answers = [true, false, null].map((available) => {
        const status = {
          available,
          loaded_model: "small",
          loading: false,
          transformers: { available, ...block("small", ["small", "owner/whisper"]) },
          gguf: { available: gguf, ...block(null, ["tiny"]) },
          mtmd: { available: true, ...block(null, []) },
          audiocpp: { available: true, ...block(null, []) },
        };
        return [
          resolveSttResidency(status, engine, false),
          sttDownloadedArtifacts(status, (key) => key),
        ];
      });
      assert.deepEqual(answers[1], answers[0]);
      assert.deepEqual(answers[2], answers[0]);
    }
  }
});
