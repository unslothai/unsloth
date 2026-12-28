// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { GenerationJob } from "../src/features/audio/hooks/use-generation-run.ts";
import type { useSpeechGeneration } from "../src/features/audio/hooks/use-speech-generation.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();

type Speech = ReturnType<typeof useSpeechGeneration>;

test("Temperature is sent once moved, and goes back to the model's own", async () => {
  const sent: Record<string, unknown>[] = [];
  const { useSpeechGeneration: use } = loadWithStubs<{
    useSpeechGeneration: (host: unknown) => Speech;
  }>(
    new URL(
      "../src/features/audio/hooks/use-speech-generation.ts",
      import.meta.url,
    ),
    loose(
      {
        react,
        "@/lib/last-prompt": { readLastPrompt: () => "Hello" },
        "../tools/registry": { audioToolPanelsFor: () => [] },
        "../api": {
          generateAudio: async (
            _text: string,
            options: Record<string, unknown>,
          ) => {
            sent.push(options);
            return { choices: [], audio: { data: "" }, clip_id: null };
          },
        },
      },
      true,
    ),
    { relativePassthrough: true },
  );
  const nothing = () => undefined;
  const status = { active_model: "orpheus", audio_type: "snac", is_gguf: true };
  let speech = {} as Speech;
  const view = open(() => {
    speech = use({
      workflow: "speak",
      status,
      connection: null,
      refreshGallery: async () => [],
      selectClip: nothing,
      setFallbackClip: nothing,
      setSelectedId: nothing,
      runGeneration: async (job: GenerationJob) =>
        job.run({
          signal: new AbortController().signal,
          finishing: nothing,
          show: async () => undefined,
        }),
    });
    return null;
  });
  const speak = async (temperature?: number | null) => {
    if (temperature !== undefined) speech.handleTemperatureChange(temperature);
    await view.settle();
    await speech.handleGenerate();
    return sent.at(-1)?.temperature;
  };
  assert.equal(await speak(), undefined);
  assert.equal(await speak(1.2), 1.2);
  assert.equal(await speak(null), undefined);
  assert.equal(speech.temperature, 0.6);
});

test("a described voice is made with the settings shown beside it, twice when two are asked for", async () => {
  const sent: Record<string, unknown>[] = [];
  const spec = (name: string) => ({ name, type: "int", description: "" });
  const values = { top_k: 20, seed: 7 };
  const setup = { two: false };
  const { useDesignGeneration: use } = loadWithStubs<{
    useDesignGeneration: (host: unknown) => () => Promise<void>;
  }>(
    new URL(
      "../src/features/audio/hooks/use-design-generation.ts",
      import.meta.url,
    ),
    loose(
      {
        react,
        "../api": {
          runAudio: async (request: Record<string, unknown>) =>
            void sent.push(request),
        },
        "../stores/simple-mode": {
          useSimpleMode: { getState: () => ({ voice: " An old sailor " }) },
        },
        "../takes": {
          ...(await import("../src/features/audio/takes.ts")),
          useSpeechTakes: { getState: () => setup },
        },
      },
      true,
    ),
    { relativePassthrough: true },
  );
  let make = async () => {};
  const ended: string[] = [];
  const view = open(() => {
    make = use({
      status: { active_model: "voices" },
      advancedOptionSpecs: [spec("top_k"), spec("seed")],
      audioOptionValues: values,
      setGenerationError: () => undefined,
      runGeneration: async (job: GenerationJob) =>
        job.run({
          signal: new AbortController().signal,
          finishing: () => void ended.push("finishing"),
          show: async () => void ended.push("shown"),
        }),
    });
    return null;
  });
  await view.settle();
  await make();
  assert.deepEqual(
    sent.map(({ instructions, options }) => ({ instructions, options })),
    [{ instructions: "An old sailor", options: { top_k: 20, seed: 7 } }],
  );
  setup.two = true;
  await make();
  assert.deepEqual(
    sent.slice(1).map(({ take, options }) => ({ take, options })),
    [
      { take: 1, options: { top_k: 20, seed: 7 } },
      { take: 2, options: { top_k: 20, seed: 8 } },
    ],
  );
  assert.deepEqual(ended, [
    "finishing",
    "shown",
    "shown",
    "finishing",
    "shown",
  ]);
});

test("the model is not moved while it is at work for another tool", async () => {
  const { RunSettings } = loadWithStubs<{
    RunSettings: (props: unknown) => unknown;
  }>(
    new URL(
      "../src/features/audio/components/run-settings.tsx",
      import.meta.url,
    ),
    loose({
      react,
      "react/jsx-runtime": jsxRuntime,
      "../audio-options": {
        splitAudioOptions: () => ({ everyday: [], advanced: [] }),
      },
    }),
  );
  const locked = async (modelBusy: boolean) => {
    const view = open(RunSettings, () => ({
      busy: null,
      modelBusy,
      audioOptionValues: {},
      mossFrameLimit: null,
    }));
    await view.settle();
    return view.find("PillTabs", { ariaLabel: "Load model into" })[0].props
      .disabled;
  };
  assert.equal(await locked(true), true);
  assert.equal(await locked(false), false);
});
