// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  mkdirSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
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
    "./portable-update": { PortableUpdate: () => "portable update" },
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

const intoVolume = (volume: string) =>
  `| docker run --rm -i -v ${volume}:/data --entrypoint sh unsloth/unsloth -c "if ls -A /data | grep -q .; then echo Nothing copied: volume ${volume} already has data. Use another volume name here and in docker run. >&2; exit 1; fi; tar -x -C /data"`;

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
    `docker exec <container> sh -c "supervisorctl stop studio >&2; tar -c -C /data/studio ." ${intoVolume("unsloth-studio")}`,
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
  assert.deepEqual(commands({ installSource: "docker", docker }), [
    `docker exec <container> sh -c "supervisorctl stop studio >&2; tar -c -C /opt/unsloth-studio . -C /root/.agents skills" ${intoVolume("unsloth-studio")}`,
    `docker exec <container> sh -c "supervisorctl stop studio >&2; tar -c -C '/root/Documents/Unsloth Studio' ." ${intoVolume("unsloth-projects")}`,
    `docker exec <container> sh -c "supervisorctl stop studio >&2; tar -c -C /srv/mine ." ${intoVolume("unsloth-projects-2")}`,
    "docker pull unsloth/unsloth",
    '-v unsloth-studio:/opt/unsloth-studio -v "unsloth-projects:/root/Documents/Unsloth Studio" -v unsloth-projects-2:/srv/mine',
  ]);
});

test("models that go with the container get a warning and a volume, not the promise", () => {
  const texts = en.settings.about.update;
  const modelVolumes = [
    "unsloth-models:/workspace/.cache/huggingface/hub",
    "unsloth-models-2:/srv/my models/hub",
  ];
  const docker = { image: "unsloth/unsloth", updater: false, modelVolumes };
  const lost = unescapeHtml(render({ installSource: "docker", docker }));
  assert.ok(lost.includes(texts.dockerModelsNotKept));
  assert.ok(lost.includes(texts.dockerPullAndAddVolume));
  assert.ok(!lost.includes(texts.dockerPullThenRecreate));
  assert.ok(!lost.includes(texts.dockerDataNotKept));
  const options =
    '-v unsloth-models:/workspace/.cache/huggingface/hub -v "unsloth-models-2:/srv/my models/hub"';
  assert.deepEqual(commands({ installSource: "docker", docker }), ["docker pull unsloth/unsloth", options]);

  const both = { ...docker, ephemeralHome: "/opt/unsloth-studio" };
  const all = unescapeHtml(render({ installSource: "docker", docker: both }));
  assert.ok(all.includes(texts.dockerDataNotKept) && all.includes(texts.dockerModelsNotKept));
  assert.equal(
    commands({ installSource: "docker", docker: both }).at(-1),
    `-v unsloth-studio:/opt/unsloth-studio ${options}`,
  );

  const kept = render({ installSource: "docker", docker: { ...docker, modelVolumes: [] } });
  assert.ok(unescapeHtml(kept).includes(texts.dockerPullThenRecreate));
});

test("the copy fills a new volume and leaves a used one untouched", { skip: process.platform === "win32" }, () => {
  const root = mkdtempSync(join(tmpdir(), "docker-copy-"));
  try {
    const [bin, home, volume] = ["bin", "home", "volume"].map((name) => join(root, name));
    for (const folder of [bin, home, volume]) mkdirSync(folder);
    writeFileSync(join(home, "studio.db-wal"), "new");
    writeFileSync(join(bin, "supervisorctl"), "#!/bin/sh\n", { mode: 0o755 });
    const docker = `#!/bin/sh\nif [ "$1" = exec ]; then shift 2; exec "$@"; fi\nexec sh -c "$(printf %s "\${10}" | sed "s#/data#${volume}#g")"\n`;
    writeFileSync(join(bin, "docker"), docker, { mode: 0o755 });
    const shown = commands({
      installSource: "docker",
      docker: { image: "unsloth/unsloth", updater: false, ephemeralHome: home },
    });
    const copy = () =>
      spawnSync("sh", ["-c", shown[0].replace("<container>", "box")], {
        encoding: "utf8",
        env: { ...process.env, PATH: `${bin}:${process.env.PATH}` },
      });
    assert.equal(copy().status, 0);
    assert.deepEqual(readdirSync(volume), ["studio.db-wal"]);

    rmSync(join(volume, "studio.db-wal"));
    writeFileSync(join(volume, "studio.db"), "old");
    const refused = copy();
    assert.equal(refused.status, 1);
    assert.match(refused.stderr, /volume unsloth-studio already has data/);
    assert.deepEqual(readdirSync(volume), ["studio.db"]);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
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

test("a portable build updates itself instead of showing install commands", () => {
  const html = render({ installSource: "portable" });
  assert.match(html, /portable update/);
  assert.doesNotMatch(html, /curl|irm|unsloth studio update/);
});
