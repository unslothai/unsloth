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

function render(props: Partial<Props>): string {
  return renderToStaticMarkup(
    React.createElement(UpdateStudioInstructions, {
      defaultShell: "unix",
      ...props,
    } as Props),
  );
}

function unescapeHtml(html: string): string {
  return html
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&quot;", '"')
    .replaceAll("&#x27;", "'")
    .replaceAll("&amp;", "&");
}

function commands(props: Partial<Props>): string[] {
  return [...render(props).matchAll(/<input[^>]*value="([^"]*)"/g)].map((m) =>
    unescapeHtml(m[1]),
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

test("data that goes with the container gets a warning and a copy command, not the promise", () => {
  const texts = en.settings.about.update;
  const docker = { image: "unsloth/unsloth", updater: true };
  const kept = unescapeHtml(render({ installSource: "docker", docker }));
  assert.ok(kept.includes(texts.dockerPullThenRecreate));
  assert.ok(!kept.includes(texts.dockerDataNotKept));

  const props = {
    installSource: "docker",
    docker: { ...docker, ephemeralHome: "/data/studio" },
  } as const;
  const lost = unescapeHtml(render(props));
  assert.ok(lost.includes(texts.dockerDataNotKept));
  assert.ok(!lost.includes(texts.dockerPullThenRecreate));
  assert.deepEqual(commands(props), [
    "docker exec <container> unsloth-studio-update",
    'docker exec <container> sh -c "supervisorctl stop studio >&2; tar -c -C /data/studio ." | docker run --rm -i -v unsloth-studio:/data --entrypoint tar unsloth/unsloth -xk -C /data',
    "docker pull unsloth/unsloth",
    "-v unsloth-studio:/data/studio",
  ]);
});

test("projects and skills an older image kept outside the data folder are copied too", () => {
  const docker = {
    image: "unsloth/unsloth",
    updater: false,
    ephemeralHome: "/opt/unsloth-studio",
    ephemeralProjects: ["/root/Documents/Unsloth Studio", "/srv/mine"],
    ephemeralSkills: "/root/.agents/skills",
  };
  const into = (volume: string) =>
    `| docker run --rm -i -v ${volume}:/data --entrypoint tar unsloth/unsloth -xk -C /data`;
  assert.deepEqual(commands({ installSource: "docker", docker }), [
    `docker exec <container> sh -c "supervisorctl stop studio >&2; tar -c -C /opt/unsloth-studio . -C /root/.agents skills" ${into("unsloth-studio")}`,
    `docker exec <container> sh -c "supervisorctl stop studio >&2; tar -c -C '/root/Documents/Unsloth Studio' ." ${into("unsloth-projects")}`,
    `docker exec <container> sh -c "supervisorctl stop studio >&2; tar -c -C /srv/mine ." ${into("unsloth-projects-2")}`,
    "docker pull unsloth/unsloth",
    '-v unsloth-studio:/opt/unsloth-studio -v "unsloth-projects:/root/Documents/Unsloth Studio" -v unsloth-projects-2:/srv/mine',
  ]);
});

test("a data folder with a space in its name stays one argument", () => {
  const docker = { image: "unsloth/unsloth", updater: false, ephemeralHome: "/data/my studio" };
  const shown = commands({ installSource: "docker", docker });
  assert.ok(shown[0].includes(`tar -c -C '/data/my studio' ."`), shown[0]);
  assert.equal(shown.at(-1), '-v "unsloth-studio:/data/my studio"');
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
