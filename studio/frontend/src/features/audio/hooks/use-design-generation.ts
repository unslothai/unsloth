// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback } from "react";

import { runAudio } from "../api";
import {
  type AudioOptionSpec,
  type AudioOptionValues,
  audioOptionsForRequest,
} from "../audio-options";
import { DESIGN_LINE } from "../simple/jobs";
import { useSimpleMode } from "../stores/simple-mode";
import { eachTake, seedForTake, useSpeechTakes } from "../takes";
import type { AudioHostState } from "./audio-host-state";
import type { RunGeneration } from "./use-generation-run";

/** A voice made from its description, saying its first line. */
export function useDesignGeneration({
  status,
  runGeneration,
  advancedOptionSpecs,
  audioOptionValues,
  setGenerationError,
}: Pick<AudioHostState, "status"> & {
  runGeneration: RunGeneration;
  advancedOptionSpecs: AudioOptionSpec[];
  audioOptionValues: AudioOptionValues;
  setGenerationError: (message: string) => void;
}) {
  const model = status?.active_model;
  return useCallback(async () => {
    const look = useSimpleMode.getState().voice.trim();
    if (!look) return;
    const { two } = useSpeechTakes.getState();
    await runGeneration({
      title: look,
      workflow: "speak",
      tool: "design",
      model,
      requiredOptions: {
        specs: advancedOptionSpecs,
        values: audioOptionValues,
        before: "generating",
      },
      run: ({ signal, finishing, show }) =>
        eachTake(
          async (take, index, last) => {
            const response = await runAudio(
              {
                ...take,
                workflow: "speak",
                text: DESIGN_LINE,
                instructions: look,
                options: seedForTake(
                  audioOptionsForRequest(
                    advancedOptionSpecs,
                    audioOptionValues,
                  ),
                  index,
                ),
              },
              signal,
            );
            if (last) finishing();
            await show({ response, text: DESIGN_LINE, workflow: "speak" });
          },
          signal,
          two,
        ),
      failed: "Could not make this voice.",
      setError: setGenerationError,
    });
  }, [
    model,
    runGeneration,
    advancedOptionSpecs,
    audioOptionValues,
    setGenerationError,
  ]);
}
