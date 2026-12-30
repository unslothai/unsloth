// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as prompt from "../src/lib/full-install-prompt.ts";
import { open, react } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";
import { readSrc } from "./helpers/kit.ts";

type Tools = typeof import("../src/features/create/create-tools.tsx");
type Toast = { text: string; action?: { label: string } };

const LIGHT = {
  chatOnlyReason: "no_torch" as string | null,
  chatOnlyHint: null as string | null,
  deviceType: "windows",
  cpuTraining: false,
  isTrainUnavailable: () => true,
  capabilitiesUnknown: () => false,
};
const host = { ...LIGHT };
const on = (over: Partial<typeof LIGHT> = {}) => Object.assign(host, LIGHT, over);

const toasts: Toast[] = [];
const { load } = createShell({
  react: { ...react, Fragment: "Fragment" },
  "@/config/env": { usePlatformStore: (select: (state: typeof host) => unknown) => select(host) },
  "@/lib/full-install-prompt": {
    ...prompt,
    useFullInstallPrompt: (select: (state: unknown) => unknown) => select(prompt.useFullInstallPrompt.getState()),
  },
  "@/lib/toast": {
    toast: { info: (text: string, options: Omit<Toast, "text">) => toasts.push({ text, ...options }) },
  },
});
const tools = load<Tools>("create-tools.tsx");
const { ToolRail, TRAIN_TOOL } = tools;

const NEEDS_GPU = /needs an NVIDIA, AMD or Intel GPU/;
const AMD_HINT = "Studio cannot open /dev/kfd; add this user to the render group.";

async function press(id: string, offerable: boolean, train: object) {
  toasts.length = 0;
  prompt.useFullInstallPrompt.setState({ offerable, open: false, openAfter: undefined });
  const page = open(ToolRail as (props: object) => unknown, () => ({
    label: "Tools",
    page: "/video",
    value: "create",
    onPick: () => assert.fail("a blocked tool opened"),
    fix: { label: "Select model", onClick: () => {} },
    tools: [
      { id: "restyle", label: "Restyle", blocked: "Restyling a video needs PyTorch.", needsPyTorch: true },
      { id: "edit", label: "Edit", blocked: "This model cannot edit." },
    ],
    apart: { ...TRAIN_TOOL, onOpen: () => assert.fail("a blocked Train opened"), ...train },
  }));
  await page.settle();
  const button = page.find("button")[["restyle", "edit", "train"].indexOf(id)];
  assert.ok(button, `no ${id} button`);
  (button.props.onClick as () => void)();
  const { open: asked, openAfter } = prompt.useFullInstallPrompt.getState();
  return {
    asked,
    openAfter,
    greyed: button.props["aria-disabled"] === true && /opacity-40/.test(String(button.props.className)),
    toasts: toasts.map(({ text, action }) => [text, action?.label]),
  };
}

test("Train without PyTorch looks pressable, opens the window at once and leads back to its page", async () => {
  on();
  for (const media of ["images", "audio"] as const)
    assert.equal(tools.useTrainBlocked(media), "Training needs PyTorch.");
  const blocked = tools.useVideoTrainBlocked(null);
  assert.equal(blocked, "Training needs PyTorch.");
  for (const media of ["images", "audio", "video"] as const) assert.equal(tools.useTrainNeedsPyTorch(media), true);
  assert.deepEqual(await press("train", true, { blocked, needsPyTorch: true }), {
    asked: true,
    openAfter: "/video",
    greyed: false,
    toasts: [],
  });
});

test("Train is greyed and says why where the window cannot open or would not help", async () => {
  for (const [offerable, needsPyTorch] of [[false, true], [true, false]])
    assert.deepEqual(await press("train", offerable, { blocked: AMD_HINT, needsPyTorch }), {
      asked: false,
      openAfter: undefined,
      greyed: true,
      toasts: [[AMD_HINT, undefined]],
    });
});

test("PyTorch is not offered for speech and video on a computer that cannot train them", () => {
  for (const over of [{ cpuTraining: true }, { deviceType: "mac" }]) {
    on(over);
    assert.match(String(tools.useTrainBlocked("audio")), NEEDS_GPU);
    assert.match(tools.useVideoTrainBlocked(null), NEEDS_GPU);
    assert.equal(tools.useTrainNeedsPyTorch("audio"), false);
    assert.equal(tools.useTrainNeedsPyTorch("video"), false);
    // SDXL trains there.
    assert.equal(tools.useTrainBlocked("images"), "Training needs PyTorch.");
    assert.equal(tools.useTrainNeedsPyTorch("images"), true);
  }
});

test("a missing permission is named, also when the server only knows that PyTorch is absent", () => {
  on({ deviceType: "linux", chatOnlyHint: AMD_HINT });
  assert.equal(tools.useTrainBlocked("images"), AMD_HINT);
  assert.equal(tools.useTrainBlocked("audio"), AMD_HINT);
  assert.equal(tools.useVideoTrainBlocked("Video needs PyTorch. Upgrade to the full install to add it."), AMD_HINT);
});

test("Video passes on the server's reason unless only PyTorch is missing", () => {
  on({ chatOnlyReason: "torch_cuda_unavailable" });
  assert.equal(tools.useVideoTrainBlocked("This host has a GPU, but video cannot use it."), "This host has a GPU, but video cannot use it.");
  on();
  assert.equal(tools.useVideoTrainBlocked("Upgrade to the full install to add it."), "Training needs PyTorch.");
});

test("the other blocked tools keep their message and button", async () => {
  const restyle = await press("restyle", true, {});
  assert.deepEqual([restyle.greyed, restyle.toasts], [true, [["Restyling a video needs PyTorch.", "Install PyTorch"]]]);
  assert.deepEqual((await press("edit", true, {})).toasts, [["This model cannot edit.", "Select model"]]);
});

test("the pages and the sidebar feed the window the right answer", () => {
  assert.match(
    readSrc("components/app-sidebar.tsx"),
    /const offerable = fullInstall !== null \|\| \(fullInstallOffered && capabilitiesUnknown\);/,
  );
  assert.match(
    readSrc("features/video/video-page.tsx"),
    /blocked: canTrain \? undefined : trainBlocked,\s*needsPyTorch: trainNeedsPyTorch,/,
  );
  // Music, Change voice, Edit words and Clean & split cannot be trained on any install.
  assert.match(
    readSrc("features/audio/audio-page.tsx"),
    /blocked: workflowTab\.createTrain \? trainBlocked : undefined,/,
  );
});
