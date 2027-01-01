// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  closeFullInstall,
  openFullInstall,
  saysPyTorchIsMissing,
  upgradeAction,
  useFullInstallPrompt,
} from "../src/lib/full-install-prompt.ts";
import { readSrc } from "./helpers/kit.ts";

test("the button is offered only where this window can add PyTorch", () => {
  useFullInstallPrompt.setState({ offerable: false, open: false, openAfter: undefined });
  assert.equal(upgradeAction(), undefined);
  useFullInstallPrompt.setState({ offerable: true });
  const action = upgradeAction("/studio");
  assert.equal(action?.label, "Install PyTorch");
  action?.onClick();
  assert.equal(useFullInstallPrompt.getState().open, true);
  assert.equal(useFullInstallPrompt.getState().openAfter, "/studio");
  closeFullInstall();
  assert.equal(useFullInstallPrompt.getState().open, false);
  // The next plain request must not reopen the page, or name the model, of the one before.
  openFullInstall("/images", { useGguf: () => {} });
  openFullInstall();
  assert.equal(useFullInstallPrompt.getState().openAfter, undefined);
  assert.equal(useFullInstallPrompt.getState().model, undefined);
  closeFullInstall();
});

test("where only training is blocked, the button is for media and its window stays open", () => {
  useFullInstallPrompt.setState({ offerable: false, offerableForMedia: true, open: false });
  assert.equal(upgradeAction(), undefined);
  upgradeAction(undefined, false)?.onClick();
  const { open, forTraining } = useFullInstallPrompt.getState();
  assert.deepEqual({ open, forTraining }, { open: true, forTraining: false });
  useFullInstallPrompt.setState({ offerableForMedia: false });
  closeFullInstall();
});

test("only a question about training stops at what blocks training alone", () => {
  const asks: [Parameters<typeof openFullInstall>, boolean][] = [
    [["/studio"], true],
    [["/images", {}], false],
    [["/video", undefined, false], false],
    [["/video"], true],
  ];
  for (const [args, forTraining] of asks) {
    openFullInstall(...args);
    assert.equal(useFullInstallPrompt.getState().forTraining, forTraining);
  }
  closeFullInstall();
});

test("every refusal the server has for a missing PyTorch is recognised", () => {
  const python = readFileSync(
    new URL("../../backend/core/inference/torch_free.py", import.meta.url),
    "utf8",
  );
  const joined = python.replace(/"\s*\n\s*"/g, "");
  const texts = [...joined.matchAll(/_MSG\s*=\s*\(?\s*"([^"]+)"/g)].map((m) => m[1]);
  assert.ok(texts.length >= 2, "torch_free.py lost its messages");
  for (const text of texts) {
    assert.ok(saysPyTorchIsMissing(text), text);
    assert.match(text, /full install/);
  }
  assert.ok(!saysPyTorchIsMissing("Out of memory"));
  assert.ok(!saysPyTorchIsMissing(undefined));
});

test("an error toast about a missing PyTorch brings the button, others stay as they are", () => {
  const toast = readSrc("lib/toast.ts");
  assert.match(
    toast,
    /!options\?\.action && \[message, options\?\.description\]\.some\(saysPyTorchIsMissing\)\s*\? \{ \.\.\.options, action: upgradeAction\(undefined, false\) \}\s*: options,/,
  );
});

test("a picked model that needs PyTorch asks before anything loads, and offers its GGUF version", () => {
  const picker = readSrc("features/model-picker/components/model-selector/pickers.tsx");
  const asks = picker.indexOf("openFullInstall(hit.group.scope");
  assert.ok(asks > 0 && asks < picker.indexOf("onSelectProp(id, meta);"), "the pick loads before it asks");
  assert.match(picker, /leadingGguf\(repoId, here\.length > 0[\s\S]*?ggufFilename: file\.filename[\s\S]*?useGguf: gguf && \(\(\) => void useGguf\(gguf\.repoId\)\)/);
  // By the catalog's own id: a copy from the original publisher is picked under another one.
  assert.match(picker, /if \(hit && pyTorchCanBeAdded && curatedArtifactNeedsPyTorch\(hit\.artifact\.repoId, hostClass, hit\.group\)\)/);
  // Rows and question share one gate, or a listed row would do nothing when clicked.
  assert.match(readSrc("hooks/use-full-install-upgrade.ts"), /return bringsVideo \|\| \(offered && capabilitiesUnknown\);/);
  assert.match(readSrc("components/app-sidebar.tsx"), /const videoInstall = useFullInstallBringsVideo\(\);/);
  const dialog = readSrc("features/settings/components/full-install-dialog.tsx");
  assert.match(dialog, /fullInstall\.useGguf[\s\S]*?"common\.cancel"[\s\S]*?fullInstall\.install"/);
});

test("the pages name what waits for the full install instead of hiding it", () => {
  const chat = readSrc("components/assistant-ui/composer-model-picker/composer-model-picker.tsx");
  assert.match(chat, /hint: t\("composerModelPicker\.empty\.needsFullInstall"\)/);
  const hub = readSrc("features/hub/catalog/model-inspector.tsx");
  assert.match(hub, /needsPyTorch \? "Needs the full install" : cpuRunsOthers \? "Needs a GPU" : "GGUF-only device"/);
  const guide = readSrc("features/onboarding/use-device-summary.ts");
  assert.match(guide, /image: !chatOnly \|\| trainLater,/);
});

test("opening Train on a light install asks before it leaves the page", () => {
  const studio = readSrc("features/studio/studio-page.tsx");
  assert.match(
    studio,
    /chatOnlyReason === "no_torch"\) openFullInstall\("\/studio"\);\s*void navigate\(\{ to: "\/chat", replace: true \}\);/,
  );
});
