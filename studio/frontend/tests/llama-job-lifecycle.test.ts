// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  heldJobRows,
  heldUpdateBannerPref,
  updateBannerAllowed,
  updateBannerComponents,
  updateComponentKey,
  updateComponentsLabel,
  updateToastTag,
  llamaReleaseChanged,
  llamaUpdateAdoptsRunningJob,
  llamaUpdatePresentation,
  llamaUpdateToastMessage,
  ownedLlamaSwitchOutcome,
} from "../src/lib/llama-job-lifecycle.ts";
import {
  type NotificationFrequency,
  notificationDue,
} from "../src/hooks/use-notification-frequency.ts";

import { readSrc } from "./helpers/kit.ts";

const SWITCH_STARTED_AT = "2026-08-12T15:00:00Z";

test("an owned switch recognizes only its explicit running and terminal states", () => {
  for (const state of ["running", "success", "error"] as const) {
    assert.equal(
      ownedLlamaSwitchOutcome(
        { state, operation: "switch", startedAt: SWITCH_STARTED_AT },
        SWITCH_STARTED_AT,
      ),
      state,
    );
  }
});

test("a lost or replaced switch is interrupted rather than successful", () => {
  for (const job of [
    { state: "idle" as const, operation: null, startedAt: null },
    {
      state: "success" as const,
      operation: "update" as const,
      startedAt: SWITCH_STARTED_AT,
    },
    {
      state: "running" as const,
      operation: "switch" as const,
      startedAt: "a-different-job",
    },
    {
      state: "success" as const,
      operation: "switch" as const,
      startedAt: null,
    },
  ]) {
    assert.equal(
      ownedLlamaSwitchOutcome(job, SWITCH_STARTED_AT),
      "interrupted",
    );
  }
});

test("a running switch hides the update banner without showing update progress", () => {
  assert.deepEqual(
    llamaUpdatePresentation(true, {
      state: "running",
      operation: "switch",
    }),
    { applying: false, visible: false, running: true },
  );
});

test("every terminal switch status restores a pending update", () => {
  for (const state of ["success", "error", "idle"] as const) {
    assert.deepEqual(
      llamaUpdatePresentation(true, { state, operation: "switch" }),
      { applying: false, visible: true, running: false },
    );
  }
});

test("a completed update stays hidden when no update remains", () => {
  assert.deepEqual(
    llamaUpdatePresentation(false, {
      state: "success",
      operation: "update",
    }),
    { applying: false, visible: false, running: false },
  );
});

test("an apply adopts an already-running update but never a switch", () => {
  // Both share one job; following a switch would mark an uninstalled release applied.
  assert.equal(
    llamaUpdateAdoptsRunningJob("already_running", {
      state: "running",
      operation: "update",
    }),
    true,
  );
  assert.equal(
    llamaUpdateAdoptsRunningJob("already_running", {
      state: "running",
      operation: "switch",
    }),
    false,
  );
  assert.equal(
    llamaUpdateAdoptsRunningJob("up_to_date", {
      state: "success",
      operation: "update",
    }),
    false,
  );
});

test("a backend migration at the installed release reports no version change", () => {
  assert.equal(
    llamaReleaseChanged(false, "b9596", "b9596-mix-4b653db"),
    false,
  );
  assert.equal(
    llamaReleaseChanged(true, "b9596", "b10715-mix-86bd2d3"),
    true,
  );
});

test("a release change still needs both tags to name it", () => {
  assert.equal(llamaReleaseChanged(true, null, "b10715-mix-86bd2d3"), false);
  assert.equal(llamaReleaseChanged(true, "b9596", null), false);
  assert.equal(llamaReleaseChanged(true, "b9596", "b9596"), false);
});

test("the banner asks the helper rather than comparing the two tags itself", () => {
  const banner = readSrc("components/llama-update-banner.tsx");
  assert.match(banner, /versionChanged: llamaReleaseChanged\(/);
  assert.doesNotMatch(banner, /installedTag !== latestTag/);
});

test("a backend migration is reported by what the job did, not by the version fields", () => {
  assert.equal(
    llamaUpdateToastMessage({
      component: "whisper.cpp",
      migrating: true,
      jobMessage: "llama.cpp is now running on vulkan.",
      updatedTag: "b9596-mix-abc",
      reloadRequired: false,
    }),
    "llama.cpp is now running on vulkan.",
  );

  assert.equal(
    llamaUpdateToastMessage({
      component: "llama.cpp",
      migrating: true,
      jobMessage:
        "llama.cpp could not be moved to vulkan right now, so the existing rocm build was kept. Try again later.",
      updatedTag: "b9596-mix-abc",
      reloadRequired: false,
    }),
    "llama.cpp could not be moved to vulkan right now, so the existing rocm build was kept. Try again later.",
  );

  assert.equal(
    llamaUpdateToastMessage({
      component: "llama.cpp",
      migrating: true,
      jobMessage: "llama.cpp is now running on vulkan.",
      updatedTag: "b9596-mix-abc",
      reloadRequired: true,
    }),
    "llama.cpp is now running on vulkan. Reload your model to use it.",
  );
});

test("an ordinary update still reports the release it moved to", () => {
  assert.equal(
    llamaUpdateToastMessage({
      component: "llama.cpp",
      migrating: false,
      jobMessage: "llama.cpp is now running on vulkan.",
      updatedTag: "b9600-mix-def",
      reloadRequired: true,
    }),
    "llama.cpp updated to b9600-mix-def. Reload your model to use it.",
  );
  assert.equal(
    llamaUpdateToastMessage({
      component: "llama.cpp",
      migrating: true,
      jobMessage: "  ",
      updatedTag: "b9600-mix-def",
      reloadRequired: false,
    }),
    "llama.cpp updated to b9600-mix-def.",
  );
});

// The job's tag is llama.cpp's, so never pin it on a bundle's components.
test("a bundle with nothing from the job names no single release", () => {
  assert.equal(
    llamaUpdateToastMessage({
      component: "llama.cpp, whisper.cpp and audio.cpp",
      migrating: true,
      jobMessage: "",
      updatedTag: null,
      reloadRequired: true,
    }),
    "llama.cpp, whisper.cpp and audio.cpp updated. Reload your model to use it.",
  );
});

// A chained apply drops llama.cpp from status mid-job, so the muting is held.
test("the switch a running card started under is held until the job is over", () => {
  let held = heldUpdateBannerPref(null, true, true);
  assert.equal(held, true);
  held = heldUpdateBannerPref(held, true, false);
  assert.equal(held, true, "the running update was taken off screen");
  held = heldUpdateBannerPref(held, true, false);
  assert.equal(held, true);
  assert.equal(heldUpdateBannerPref(held, false, false), null);
});

test("a muted card stays muted for a job it never showed", () => {
  assert.equal(heldUpdateBannerPref(null, true, false), false);
  assert.equal(heldUpdateBannerPref(null, false, true), null);
});

test("the card lists every component Update will install", () => {
  const none = { llama: false, whisper: false, audio: false };
  assert.deepEqual(updateBannerComponents({ llama: true, whisper: true, audio: true }), [
    "llama.cpp",
    "whisper.cpp",
    "audio.cpp",
  ]);
  assert.deepEqual(
    updateBannerComponents({ llama: false, whisper: true, audio: false }),
    ["whisper.cpp"],
  );
  assert.deepEqual(updateBannerComponents(none), []);
});

test("the card names its components in install order", () => {
  assert.equal(updateComponentsLabel(["whisper.cpp"]), "whisper.cpp");
  assert.equal(
    updateComponentsLabel(["llama.cpp", "audio.cpp"]),
    "Unsloth optimized llama.cpp and audio.cpp",
  );
  assert.equal(
    updateComponentsLabel(["llama.cpp", "whisper.cpp", "audio.cpp"]),
    "Unsloth optimized llama.cpp, whisper.cpp and audio.cpp",
  );
});

test("one due component opens the card for all of them", () => {
  const listed = ["llama.cpp", "whisper.cpp"] as const;
  const noneMuted = { llama: false, whisper: false, audio: false };
  assert.equal(
    updateBannerAllowed(listed, { llama: false, whisper: true, audio: false }, noneMuted, false),
    true,
  );
  assert.equal(
    updateBannerAllowed(listed, { llama: false, whisper: false, audio: true }, noneMuted, false),
    false,
    "audio.cpp is due but has nothing listed",
  );
  assert.equal(
    updateBannerAllowed(listed, { llama: false, whisper: false, audio: false }, noneMuted, true),
    true,
  );
});

// Off means the component never asks for the card, not that the card hides it.
test("a muted component is listed but never opens or holds the card", () => {
  const listed = ["llama.cpp", "whisper.cpp"] as const;
  const whisperOff = { llama: false, whisper: true, audio: false };
  assert.equal(
    updateBannerAllowed(listed, { llama: false, whisper: true, audio: false }, whisperOff, false),
    false,
  );
  assert.equal(
    updateBannerAllowed(listed, { llama: true, whisper: false, audio: false }, whisperOff, false),
    true,
  );
  assert.equal(
    updateBannerAllowed(
      listed,
      { llama: false, whisper: false, audio: false },
      { llama: true, whisper: true, audio: false },
      true,
    ),
    false,
  );
});

test("a failed phase hands the card back to what is still pending", () => {
  const all = ["llama.cpp", "whisper.cpp", "audio.cpp"];
  let held = heldJobRows<string>(null, true, all);
  assert.deepEqual(held, all);
  held = heldJobRows(held, true, ["whisper.cpp", "audio.cpp"]);
  held = heldJobRows(held, true, ["audio.cpp"]);
  assert.deepEqual(held, all);
  held = heldJobRows(held, false, ["audio.cpp"]);
  assert.equal(held, null);
  held = heldJobRows(held, true, ["audio.cpp"]);
  assert.deepEqual(held, ["audio.cpp"]);
  assert.equal(heldJobRows<string>(null, true, []), null);
});

// Recording only one component made one pending job return once per component.
function appearances(
  listed: ReturnType<typeof updateBannerComponents>,
  frequency: Record<"llama" | "whisper" | "audio", NotificationFrequency>,
  launches: number[],
): number[] {
  const lastShown: Record<string, number | null> = {
    llama: null,
    whisper: null,
    audio: null,
  };
  const shownAt: number[] = [];
  for (const now of launches) {
    const due = {
      llama: notificationDue(frequency.llama, lastShown.llama, now),
      whisper: notificationDue(frequency.whisper, lastShown.whisper, now),
      audio: notificationDue(frequency.audio, lastShown.audio, now),
    };
    const noneMuted = { llama: false, whisper: false, audio: false };
    if (!updateBannerAllowed(listed, due, noneMuted, false)) continue;
    shownAt.push(now);
    for (const component of listed) {
      lastShown[updateComponentKey(component)] = now;
    }
  }
  return shownAt;
}

test("one pending job interrupts once per quiet period, not once per component", () => {
  const HOUR = 60 * 60 * 1000;
  const start = 1_000_000_000_000;
  const sameDay = [start, start + HOUR, start + 2 * HOUR, start + 3 * HOUR];
  assert.deepEqual(
    appearances(
      ["whisper.cpp", "audio.cpp"],
      { llama: "always", whisper: "biweekly", audio: "biweekly" },
      sameDay,
    ),
    [start],
  );
  assert.deepEqual(
    appearances(
      ["llama.cpp", "whisper.cpp", "audio.cpp"],
      { llama: "daily", whisper: "biweekly", audio: "biweekly" },
      sameDay,
    ),
    [start],
  );
  assert.deepEqual(
    appearances(
      ["llama.cpp", "whisper.cpp"],
      { llama: "daily", whisper: "biweekly", audio: "biweekly" },
      [start, start + 25 * HOUR],
    ),
    [start, start + 25 * HOUR],
  );
});

test("a finished update reports the release its card advertised", () => {
  assert.equal(
    updateToastTag("whisper.cpp", "b11100", "v1.9.4-unsloth.4"),
    "v1.9.4-unsloth.4",
  );
  assert.equal(updateToastTag("llama.cpp", "b11100", "b11100"), "b11100");
  assert.equal(
    updateToastTag("audio.cpp", "b11100", "v0.9.0-unsloth.1"),
    "v0.9.0-unsloth.1",
  );
  assert.equal(updateToastTag("whisper.cpp", "b11100", null), "b11100");
  assert.equal(updateToastTag("llama.cpp", null, "b11100"), "b11100");
  assert.equal(updateToastTag("llama.cpp", null, null), null);
});

// update_available is a union; a whisper.cpp or audio.cpp offer must not show this button.
test("chat settings offer the llama.cpp update only for a llama.cpp release", () => {
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  assert.match(sheet, /mtpUpdatable && llamaUpdateStatus\?\.llama\.update_available/);
  assert.doesNotMatch(sheet, /llamaUpdateStatus\?\.update_available/);
});

// whisper.cpp rides along: its own releases never open the card, so it has no notification setting.
test("whisper.cpp opens the update card only for a retry or a withdrawn release", () => {
  const banner = readSrc("components/llama-update-banner.tsx");
  assert.match(banner, /const due: UpdateComponentFlags = \{[^}]*whisper: whisperRetry,/);
  assert.match(banner, /const muted: UpdateComponentFlags = \{[^}]*whisper: !whisperRetry,/);
  assert.match(
    banner,
    /const whisperRetry =\s*Boolean\(status\?\.whisper\?\.withdrawn\) \|\|\s*\(status\?\.job\.state === "error" && status\.job\.whisperFailed\);/,
  );
  assert.match(banner, /\.filter\(\(row\) => row\.withdrawn\)[\s\S]*?t\("runtimeUpdate\.takenBack"/);
  const general = readSrc("features/settings/tabs/general-tab.tsx");
  assert.doesNotMatch(general, /channel="whisper"/);
  const listed = ["whisper.cpp"] as const;
  assert.equal(
    updateBannerAllowed(
      listed,
      { llama: false, whisper: false, audio: false },
      { llama: false, whisper: true, audio: false },
      false,
    ),
    false,
  );
});

test("a failed whisper.cpp phase reopens the card for its retry", () => {
  assert.equal(
    updateBannerAllowed(
      ["whisper.cpp"],
      { llama: false, whisper: true, audio: false },
      { llama: false, whisper: false, audio: false },
      false,
    ),
    true,
  );
});

test("an update that reloaded the model does not ask for a manual reload", () => {
  assert.equal(
    llamaUpdateToastMessage({
      component: "llama.cpp",
      migrating: false,
      jobMessage: "Updated llama.cpp to b9600-mix-def. Reloaded unsloth/Qwen4-35B-A3B-GGUF on the new build.",
      updatedTag: "b9600-mix-def",
      reloadRequired: true,
    }),
    "llama.cpp updated to b9600-mix-def. Your model was reloaded.",
  );
  assert.equal(
    llamaUpdateToastMessage({
      component: "llama.cpp",
      migrating: false,
      jobMessage: "Could not restore your model automatically (boom). Reload your model to use it.",
      updatedTag: "b9600-mix-def",
      reloadRequired: true,
    }),
    "llama.cpp updated to b9600-mix-def. Reload your model to use it.",
  );
  assert.equal(
    llamaUpdateToastMessage({
      component: "llama.cpp",
      migrating: false,
      jobMessage:
        "Updated llama.cpp to b9600-mix-def. Could not restore x automatically (reloaded 'a', expected 'b'). Reload your model to use it.",
      updatedTag: "b9600-mix-def",
      reloadRequired: true,
    }),
    "llama.cpp updated to b9600-mix-def. Reload your model to use it.",
  );
});
