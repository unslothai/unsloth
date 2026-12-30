// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A failed generation's toast shows the backend's reason, the exception class and first line.

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const MISMATCH =
  "Video generation failed. RuntimeError: Input type (CPUBFloat16Type) and weight type " +
  "(CUDABFloat16Type) should be the same";

test("the backend's failure reason becomes the toast description", async () => {
  const { videoFailureToast } = await import("../src/features/video/generation-failure.ts");
  assert.deepEqual(videoFailureToast(MISMATCH), {
    title: "Video generation failed.",
    errorType: "RuntimeError",
    detail: "Input type (CPUBFloat16Type) and weight type (CUDABFloat16Type) should be the same",
  });
  assert.deepEqual(videoFailureToast("Video generation failed. KeyError"), {
    title: "Video generation failed.",
    errorType: "KeyError",
    detail: null,
  });
});

test("fixed backend text and an empty error keep the logged-failure title", async () => {
  const { videoFailureToast } = await import("../src/features/video/generation-failure.ts");
  const oom =
    "Video generation failed. The renderer crashed. See Settings > Logs.";
  assert.deepEqual(videoFailureToast(oom), {
    title: "Video generation failed.",
    errorType: null,
    detail: "The renderer crashed. See Settings > Logs.",
  });
  for (const empty of [null, undefined, "", "  "]) {
    assert.deepEqual(videoFailureToast(empty), {
      title: "Video generation failed.",
      errorType: null,
      detail: null,
    });
  }
});

test("a MiniMax-H3 memory refusal is shown whole, with the clip that fits", async () => {
  const { videoFailureToast } = await import("../src/features/video/generation-failure.ts");
  const refusal =
    "MiniMax-H3 needs about 36 GB available system RAM at this VRAM tier; 29 GB is available. " +
    "A clip of 5 s at 1344x768 fits. Or load the GGUF artifact instead.";
  assert.deepEqual(videoFailureToast(`Video generation failed. ${refusal}`), {
    title: "Video generation failed.",
    errorType: null,
    detail: refusal,
  });
});

test("a failure whose cause mentions cancelled still shows", async () => {
  const { videoFailureToast } = await import("../src/features/video/generation-failure.ts");
  const failure = videoFailureToast(
    "Video generation failed. CancelledError: the offload stream was cancelled",
  );
  assert.equal(failure?.errorType, "CancelledError");
});

test("the user's own Cancel stays silent", async () => {
  const { videoFailureToast } = await import("../src/features/video/generation-failure.ts");
  assert.equal(videoFailureToast("Video generation was cancelled."), null);
  const refused = "The provider could not make this clip: cancelled by the content filter";
  assert.equal(videoFailureToast(refused)?.title, refused);
});

test("a failure is told once: a reopened page asks before it repeats the server's last outcome", async () => {
  const { store } = installLocalStorageFake();
  const { failureTold, rememberFailureTold } = await import("../src/features/video/generation-failure.ts");
  assert.equal(failureTold("one"), false);
  rememberFailureTold("one");
  assert.equal(failureTold("one"), true);
  assert.equal(failureTold("two"), false, "the next failed clip is told");
  assert.equal(failureTold(null), false, "a failure without a name is always told");
  store.clear();
  assert.equal(failureTold("one"), false);
  // Clips that rendered beside the followed one are told by the same helper.
  assert.match(readSrc("features/video/use-more-clips.ts"), /tryAgain\(reading\.progress\), clip\.videoId\);/);
});

test("every failure toast on the Video page goes through one helper", () => {
  const page = readSrc("features/video/video-page.tsx");
  assert.match(page, /showVideoFailureToast\(p\.error, tryClipAgain\(p\), p\.video_id\);/);
  assert.match(page, /if \(tryAgain \|\| !failureTold\(g\.video_id\)\) showVideoFailureToast\(g\.error, tryAgain, g\.video_id\);/);
  assert.match(page, /if \(!showVideoFailureToast\(refusal\) && refusal\) toast\.error\(refusal\);/);
  assert.match(page, /action: tryAgain \? \{ label: "Try again", onClick: tryAgain \} : generationFailureLogsAction\(title\)/);
  assert.match(page, /onFailed: showVideoFailureToast,/);
  assert.doesNotMatch(page, /if \(!msg\.toLowerCase\(\)\.includes\("cancelled"\)\)/);
});
