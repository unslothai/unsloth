// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { completeImport, importedRecipe, recipeSettings } from "../src/features/images/lib/image-metadata.ts";
import { readText } from "./helpers/kit.ts";

// The server's reader for clips runs through the same table: backend/tests/test_video_metadata.py.
const TABLE = JSON.parse(readText("../../backend/tests/fixtures/workflow_texts.json")) as {
  name: string;
  prompt: string;
  negative: string;
  notes: string[];
  guidance?: number;
  graph: Record<string, [string, Record<string, unknown>]>;
}[];

for (const row of TABLE)
  test(`the texts and LoRAs of another program's workflow: ${row.name}`, () => {
    const graph = Object.fromEntries(
      Object.entries(row.graph).map(([id, [class_type, inputs]]) => [id, { class_type, inputs }]),
    );
    const recipe = importedRecipe({ comfyPrompt: JSON.stringify(graph) }, "sdxl")!;
    const settings = recipeSettings(recipe, { width: 1024, height: 1024, steps: 8, guidance: 1 });
    const { missed } = completeImport(recipe, settings, () => true, "", () => "");
    const notes = [...missed, ...((recipe.parameters_not_applied as string[] | undefined) ?? [])];
    assert.deepEqual([recipe.prompt, recipe.negative_prompt ?? ""], [row.prompt, row.negative]);
    if (row.guidance !== undefined) assert.equal(recipe.guidance, row.guidance);
    assert.deepEqual(notes.map((note) => note.replace(/^(LoRA \S+) \(.*/, "$1")), row.notes);
  });
