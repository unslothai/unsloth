// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { AnyAudioToolPanel } from "../../src/features/audio/tools/types.ts";
import type { AudioWorkflowId } from "../../src/features/audio/workflows.ts";
import { registerBundlerResolver } from "./kit.ts";
import { loose } from "./loose-stubs.ts";
import { loadWithStubs } from "./module-stubs.ts";

registerBundlerResolver();
const FEATURE = new URL("../../src/features/audio/", import.meta.url);
const logic = Object.fromEntries(
  await Promise.all(
    [
      "tools/panel-logic",
      "tools/convert-panel-logic",
      "tools/edit-panel-logic",
      "tools/music-panel-logic",
      "tools/select",
      "separate-policy",
    ].map(async (path) => [
      path.startsWith("tools/") ? path.replace("tools/", "./") : `../${path}`,
      await import(new URL(`${path}.ts`, FEATURE).href),
    ]),
  ),
);
const load = (name: string, stubs: Record<string, unknown> = {}) =>
  loadWithStubs<Record<string, unknown>>(
    new URL(`tools/${name}.tsx`, FEATURE),
    loose({ ...logic, ...stubs }),
  );

/** The very list the settings are drawn from. */
const { AUDIO_TOOL_PANELS } = load(
  "registry",
  Object.fromEntries(
    ["speak", "clone", "edit", "convert", "music", "separate"].map((tool) => [
      `./${tool}-panels`,
      load(`${tool}-panels`),
    ]),
  ),
) as { AUDIO_TOOL_PANELS: readonly AnyAudioToolPanel[] };

export const panelsOf = (workflow: AudioWorkflowId) =>
  AUDIO_TOOL_PANELS.filter(({ workflows }) => workflows.includes(workflow));
