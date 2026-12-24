// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as motion from "motion/react";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import { en } from "../src/i18n/locales/en.ts";
import type * as UpdateInstructionsModule from "../src/features/settings/components/update-studio-instructions.tsx";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function translate(key: string): string {
  let value: unknown = en;
  for (const part of key.split(".")) {
    value = (value as Record<string, unknown>)[part];
  }
  return typeof value === "string" ? value : key;
}

const { UpdateStudioInstructions } = loadWithStubs<
  typeof UpdateInstructionsModule
>(
  new URL(
    "../src/features/settings/components/update-studio-instructions.tsx",
    import.meta.url,
  ),
  {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "motion/react": motion,
    "@/components/segmented-control": { SegmentedPill: () => null },
    "@/hooks/use-copy-feedback": { useCopyFeedback: () => ({ copied: false }) },
    "@/i18n": { useT: () => translate },
    "@/lib/tick-icon": { Tick02Icon: {} },
    "@/lib/utils": {
      cn: (...parts: unknown[]) => parts.filter(Boolean).join(" "),
    },
    "@hugeicons/core-free-icons": { ArrowUpRight01Icon: {} },
    "@/lib/copy-icon": { Copy01Icon: {} },
    "@hugeicons/react": { HugeiconsIcon: () => null },
  },
);

type Props = React.ComponentProps<typeof UpdateStudioInstructions>;

function commands(props: Partial<Props>): string[] {
  const html = renderToStaticMarkup(
    React.createElement(UpdateStudioInstructions, {
      defaultShell: "unix",
      ...props,
    } as Props),
  );
  return [...html.matchAll(/<input[^>]*value="([^"]*)"/g)].map((m) =>
    m[1].replaceAll("&lt;", "<").replaceAll("&gt;", ">"),
  );
}

test("the NVIDIA image offers its in-place updater and a pull, never git or the host installer", () => {
  const shown = commands({
    installSource: "docker",
    docker: { image: "unsloth/unsloth", updater: true },
  });
  assert.deepEqual(shown, [
    "docker exec <container> unsloth-studio-update",
    "docker pull unsloth/unsloth",
  ]);
});

test("the ROCm image, which has no updater, offers a pull of its own tag", () => {
  const shown = commands({
    installSource: "docker",
    docker: { image: "unsloth/unsloth-rocm:gfx906-studio", updater: false },
  });
  assert.deepEqual(shown, ["docker pull unsloth/unsloth-rocm:gfx906-studio"]);
});

test("a real source checkout still pulls and reruns the local installer", () => {
  const shown = commands({ installSource: "editable" });
  assert.ok(shown.includes("git pull --ff-only"));
  assert.ok(shown.includes("./install.sh --local"));
  assert.ok(!shown.some((c) => c.startsWith("docker")));
});

test("a PyPI install keeps the installer command", () => {
  const shown = commands({ installSource: "pypi" });
  assert.deepEqual(shown, ["curl -fsSL https://unsloth.ai/install.sh | sh"]);
});
