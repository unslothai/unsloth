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

const host = {
  chatOnlyReason: "no_torch" as string | null,
  chatOnlyHint: null as string | null,
  cpuTraining: false,
  isTrainUnavailable: () => true,
  capabilitiesUnknown: () => false,
};
const toasts: Toast[] = [];
const { load } = createShell({
  react: { ...react, Fragment: "Fragment" },
  "@/config/env": { usePlatformStore: (select: (state: typeof host) => unknown) => select(host) },
  "@/lib/full-install-prompt": prompt,
  "@/lib/toast": {
    toast: { info: (text: string, options: Omit<Toast, "text">) => toasts.push({ text, ...options }) },
  },
});
const { ToolRail, TRAIN_TOOL, useTrainBlocked, useVideoTrainBlocked } = load<Tools>("create-tools.tsx");

async function press(label: string, offerable: boolean, train: object) {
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
  const button = page.find("button").find(({ props }) => String(props.title).startsWith(label));
  assert.ok(button, `no ${label} button`);
  (button.props.onClick as () => void)();
  const { open: asked, openAfter } = prompt.useFullInstallPrompt.getState();
  return { asked, openAfter, toasts: toasts.map(({ text, action }) => [text, action?.label]) };
}

test("Train without PyTorch opens the window at once, and leads back to its page", async () => {
  const blocked = useTrainBlocked();
  assert.equal(blocked, "Training needs PyTorch.");
  assert.deepEqual(await press("Training", true, { blocked, needsPyTorch: true }), {
    asked: true,
    openAfter: "/video",
    toasts: [],
  });
});

test("Train says why where PyTorch cannot be added or would not help, without a button", async () => {
  host.chatOnlyHint = "Training on this Mac needs MLX, which requires macOS 14 or later.";
  const blocked = useTrainBlocked();
  host.chatOnlyHint = null;
  assert.equal(blocked, "Training on this Mac needs MLX, which requires macOS 14 or later.");
  for (const [offerable, needsPyTorch] of [[false, true], [true, false]])
    assert.deepEqual(await press("Training", offerable, { blocked, needsPyTorch }), {
      asked: false,
      openAfter: undefined,
      toasts: [[blocked, undefined]],
    });
});

test("Video names what keeps it from training", () => {
  assert.equal(useVideoTrainBlocked(null), "Training needs PyTorch.");
  assert.equal(useVideoTrainBlocked("Video needs a GPU."), "Video needs a GPU.");
  host.cpuTraining = true;
  assert.match(useVideoTrainBlocked(null), /graphics card that PyTorch can use/);
  host.cpuTraining = false;
});

test("the other blocked tools keep their message and button", async () => {
  assert.deepEqual((await press("Restyling", true, {})).toasts, [["Restyling a video needs PyTorch.", "Install PyTorch"]]);
  assert.deepEqual((await press("This model", true, {})).toasts, [["This model cannot edit.", "Select model"]]);
});

test("PyTorch is offered only where its window can open", () => {
  assert.match(
    readSrc("components/app-sidebar.tsx"),
    /const offerable = fullInstall !== null \|\| \(fullInstallOffered && capabilitiesUnknown\);/,
  );
  const video = readSrc("features/video/video-page.tsx");
  assert.match(video, /blocked: canTrain \? undefined : trainBlocked,\s*needsPyTorch: pyTorchBringsVideo,/);
  assert.match(
    video,
    /const pyTorchBringsVideo = offerFullInstall \|\| \(fullInstall !== null && hardware\.videoNativeOnly\);/,
  );
});
