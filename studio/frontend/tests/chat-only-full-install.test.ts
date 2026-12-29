// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrcAsync, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { canUpgradeToFullInstall, fullInstallCommand } = await import(
  "../src/hooks/tauri-repair-context.ts"
);
const { SETTINGS_SEARCH_KEYWORDS, createSettingsSearchIndex, renderedSearchEntries } =
  await import("../src/features/settings/settings-search.ts");
const { en } = await import("../src/i18n/locales/en.ts");

const managed = { repairInstall: () => Promise.resolve(), isExternalServer: false };
const external = { repairInstall: () => Promise.resolve(), isExternalServer: true };

const MAC_HINT = "Training on this Mac needs MLX, which requires macOS 14 or later.";

test("only a measured no_torch verdict with a managed repair can be upgraded", () => {
  assert.equal(canUpgradeToFullInstall("no_torch", null, true, managed), true);
  assert.equal(canUpgradeToFullInstall("no_torch", null, false, managed), false);
  assert.equal(canUpgradeToFullInstall("no_torch", null, true, null), false);
  assert.equal(canUpgradeToFullInstall("no_torch", null, true, external), false);
  assert.equal(canUpgradeToFullInstall("no_torch", MAC_HINT, true, managed), false);
  for (const reason of [
    "no_gpu",
    "intel_mac",
    "rosetta",
    "mlx_unavailable",
    "torch_cpu_build",
    "torch_cuda_unavailable",
    "detection_failed",
    null,
  ]) {
    assert.equal(canUpgradeToFullInstall(reason, null, true, managed), false, String(reason));
  }
});

test("Settings search finds the row by what a Chat only user would type", () => {
  const index = createSettingsSearchIndex({ desktop: true, closeToTray: true, menuBarIcon: false });
  const entry = "settings.general.fullInstall.label";
  assert.ok(index.general.includes(entry));
  assert.ok(renderedSearchEntries(index, "general", "huggingface", true, true).includes(entry));
  // A full install renders no row, so search must not scroll to it.
  assert.ok(!renderedSearchEntries(index, "general", "huggingface", true, false).includes(entry));
  assert.ok(
    !createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false }).general.includes(entry),
  );

  const keywordsKey = SETTINGS_SEARCH_KEYWORDS[entry];
  assert.equal(keywordsKey, "settings.general.fullInstall.keywords");
  const keywords = en.settings.general.fullInstall.keywords;
  for (const query of ["full install", "upgrade", "add training", "train", "pytorch", "chat only", "export", "video"]) {
    assert.ok(keywords.includes(query), query);
  }
});

test("the Chat only confirm copy states the download and does not claim a reinstall", () => {
  const full = en.settings.general.fullInstall;
  assert.match(full.confirmDescription, /gigabytes/);
  assert.doesNotMatch(full.confirmDescription, /reinstall/i);
  for (const unlocked of ["training", "export", "video", "safetensors", "image generation"]) {
    assert.match(full.confirmDescription, new RegExp(unlocked));
  }
  const repair = en.settings.general.repairInstall;
  assert.match(repair.confirmDescriptionChatOnly, /upgrades it to the full install with PyTorch/);
  assert.doesNotMatch(repair.confirmDescriptionChatOnly, /reinstalls/);
});

test("the CPU-only Chat only copy offers CPU training and none of the GPU features", () => {
  const full = en.settings.general.fullInstall;
  for (const text of [full.descriptionCpu, full.confirmDescriptionCpu]) {
    assert.match(text, /training on the CPU/);
    for (const gpuOnly of ["export", "video", "safetensors"]) {
      assert.doesNotMatch(text, new RegExp(gpuOnly));
    }
  }
  assert.match(full.confirmDescriptionCpu, /at least 5 GB of disk space/);
  assert.doesNotMatch(full.confirmDescriptionCpu, /reinstall/i);
});

test("the greyed Train row points at the Install type row, not at Danger zone", async () => {
  const source = await readSrcAsync("components/app-sidebar.tsx");
  const hint = /const trainDisabledHint: string \| undefined = ([\s\S]*?\n\s*: undefined);/.exec(source);
  assert.ok(hint, "could not find trainDisabledHint");
  const forNoTorch = (canRepair: boolean, chatOnlyHint: string | null = null) =>
    new Function(
      "trainBlocked",
      "chatOnlyReason",
      "chatOnlyDetail",
      "chatOnlyHint",
      "canRepair",
      `return ${hint[1]};`,
    )(true, "no_torch", null, chatOnlyHint, canRepair) as string;
  assert.match(forNoTorch(true), /Use Upgrade to full install in Settings/);
  assert.doesNotMatch(forNoTorch(true), /Repair installation/);
  assert.match(forNoTorch(false), /--no-torch/);
  assert.equal(forNoTorch(true, MAC_HINT), MAC_HINT);
  assert.equal(forNoTorch(false, MAC_HINT), MAC_HINT);
});

test("the greyed Train row opens the full install dialog when the upgrade is offered", async () => {
  const source = await readSrcAsync("components/app-sidebar.tsx");
  const row = /train: \{[\s\S]*?\n    \},\n/.exec(source);
  assert.ok(row, "could not find the train nav row");
  assert.match(row[0], /disabled: trainBlocked && !fullInstall,/);
  // A light install is the default, so a greyed Train would look broken to every new user.
  assert.doesNotMatch(row[0], /dimmed/);
  assert.match(row[0], /setFullInstallOpen\(true\)/);
  assert.match(row[0], /5 GB/);
  assert.match(row[0], /if \(trainBlocked\) \{[\s\S]*?return;\n        \}\n        navigateFromRow/);
  assert.match(row[0], /onIntent: \(\) => \{\n        if \(trainBlocked\) return;/);
  assert.match(source, /<FullInstallDialog\s+open=\{fullInstallOpen\}/);
  assert.match(source, /onConfirm=\{\(\) => void fullInstall\.repairInstall\("\/studio"\)\}/);
  assert.match(en.settings.general.fullInstall.confirmDescription, /at least 5 GB of disk space/);
});

test("the Train hint and the Export banner both carry an Install Training button", async () => {
  const sidebar = await readSrcAsync("components/app-sidebar.tsx");
  const row = /train: \{[\s\S]*?\n    \},\n/.exec(sidebar);
  assert.ok(row, "could not find the train nav row");
  assert.match(
    row[0],
    /tooltipAction: fullInstall\s*\? \{ label: "Install Training", onClick: \(\) => setFullInstallOpen\(true\) \}\s*: undefined,/,
  );
  assert.match(sidebar, /tooltipAction=\{rowState\.pending \? undefined : row\.tooltipAction\}/);
  assert.match(sidebar, /<Button size="xs" onClick=\{tooltipAction\.onClick\}>/);
  // The More flyout renders no button, so its title keeps the click guidance.
  assert.match(sidebar, /row\.tooltipAction && !rowState\.pending\s*\? `\$\{rowState\.tooltip\} Click to install it\.`/);
  // The nav provider disables hoverable tooltips; a tooltip with a button must opt back in.
  assert.match(sidebar, /interactiveTooltip=\{Boolean\(tooltip && tooltipAction\)\}/);

  const exportPage = await readSrcAsync("features/export/export-page.tsx");
  const banner = /<AlertTitle>Export unavailable<\/AlertTitle>[\s\S]*?<\/Alert>/.exec(exportPage);
  assert.ok(banner, "could not find the Export unavailable banner");
  assert.match(banner[0], /\{offerFullInstall && \([\s\S]*?setFullInstallOpen\(true\)[\s\S]*?Install Training/);
  // Without a GPU a full install still cannot export, so the banner does not offer it.
  assert.match(
    exportPage,
    /const offerFullInstall = canUpgrade && hardware\.exportUnsupportedReason === "no_torch";/,
  );
  assert.match(exportPage, /<FullInstallDialog\s+open=\{fullInstallOpen\}/);
});

test("the desktop app leaves PyTorch out unless it is ticked, and a Mac keeps it", async () => {
  const source = await readSrcAsync("components/tauri/startup-screen.tsx");
  assert.match(
    source,
    /const \[training, setTraining\] = useState\(\s*\(\) => usePlatformStore\.getState\(\)\.deviceType === "mac",\s*\);\s*const chatOnly = !training;/,
  );
  assert.match(source, /id="install-training"\s+checked=\{training\}/);
  assert.match(en.desktopStartup.includeTraining, /5 GB.*later/);
  // The choice travels with every way out of the first screen.
  assert.equal(source.match(/onInstall\(\{[^}]*chatOnly \}\)/g)?.length, 3);
});

test("the web app shows the command of its own system, which also picks the newest PyTorch", async () => {
  assert.equal(
    fullInstallCommand("linux"),
    "curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_TORCH_UPGRADE=1 sh",
  );
  assert.equal(fullInstallCommand("mac"), fullInstallCommand("linux"));
  assert.equal(
    fullInstallCommand("windows"),
    "$env:UNSLOTH_TORCH_UPGRADE='1'; irm https://unsloth.ai/install.ps1 | iex",
  );
  const dialog = await readSrcAsync("features/settings/components/full-install-dialog.tsx");
  assert.match(dialog, /\{!isTauri && \([\s\S]*?<CommandBlock command=\{fullInstallCommand\(deviceType\)\} \/>/);
  assert.match(dialog, /\{isTauri && \(\s*<Button[\s\S]*?onConfirm\(\);/);
  const hook = await readSrcAsync("hooks/use-full-install-upgrade.ts");
  assert.match(hook, /if \(isTauri\) return repair;\s*return isOwner \? BY_COMMAND : null;/);
});

test("Train opens by itself once the upgrade has restarted the server", async () => {
  const provider = await readSrcAsync("app/provider.tsx");
  assert.match(provider, /openAfterUpgradeRef\.current = openAfter \?\? null;/);
  assert.match(
    provider,
    /if \(!canMountApp \|\| !openAfter\) return;\s*openAfterUpgradeRef\.current = null;\s*void navigate\(\{ to: openAfter \}\);/,
  );
});
