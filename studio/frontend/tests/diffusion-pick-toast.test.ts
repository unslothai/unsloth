// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { register } from "node:module";

register("./helpers/toast-resolver.mjs", import.meta.url);

const { calls } = await import("./helpers/toast-stub.mjs");
const { createPickToast } = await import("../src/lib/diffusion-pick-toast.ts");
const { readSrc } = await import("./helpers/kit.ts");

type Raise = {
  kind: string;
  id?: string;
  options?: { id?: string; description?: unknown; onDismiss?: () => void };
};

function make() {
  calls.length = 0;
  return createPickToast({
    describe: (phase) => phase,
  });
}

function shown(): Raise[] {
  return (calls as Raise[]).slice();
}

test("a pick raises its toast at once, before any plan or download", () => {
  const pick = make();
  const id = pick.show();
  assert.deepEqual(
    shown().map((c) => [c.kind, c.options?.id, c.options?.description]),
    [["default", id, "preparing"]],
  );
});

test("each pick keeps its model name through its phases", () => {
  calls.length = 0;
  const pick = createPickToast({ describe: (phase, modelName) => ({ phase, modelName }) });
  const id = pick.show("unsloth/flux-3-image-klein-FP8");
  pick.setPhase(id, "downloading");
  pick.setPhase(id, "waiting");
  assert.deepEqual(
    shown().filter((c) => c.kind !== "dismiss").map((c) => c.options?.description),
    ["preparing", "waiting"].map((phase) => ({ phase, modelName: "unsloth/flux-3-image-klein-FP8" })),
  );
  const next = pick.show("another/model");
  calls.length = 0;
  pick.setPhase(id, "ready");
  pick.setPhase(next, "queued");
  assert.deepEqual(shown().map((c) => c.options?.description), [
    { phase: "queued", modelName: "another/model" },
  ]);
});

test("a newer pick replaces the older toast, and the stale pick cannot touch it", () => {
  const pick = make();
  const older = pick.show();
  const newer = pick.show();
  assert.notEqual(older, newer);
  assert.deepEqual(shown()[1], { kind: "dismiss", id: older });

  calls.length = 0;
  pick.dismiss(older);
  pick.setPhase(older, "queued");
  assert.deepEqual(shown(), []);
  assert.equal(pick.take(older), undefined);
});

test("a download shows only in the Downloads box, and what comes after it gets a new toast", () => {
  const pick = make();
  const id = pick.show();
  calls.length = 0;
  pick.setPhase(id, "downloading");
  assert.deepEqual(shown(), [{ kind: "dismiss", id }]);
  pick.setPhase(id, "downloading");
  assert.equal(shown().length, 1);

  calls.length = 0;
  pick.setPhase(id, "waiting");
  const later = shown().at(-1)?.options;
  assert.equal(later?.description, "waiting");
  assert.notEqual(later?.id, id);
  assert.equal(pick.take(id), later?.id);
});

test("the Images and Video toasts never share an id", () => {
  const images = make();
  const video = createPickToast({ describe: (phase) => phase });
  const imagesId = images.show();
  const videoId = video.show();
  assert.notEqual(imagesId, videoId);

  calls.length = 0;
  images.dismissAll();
  assert.deepEqual(shown(), [{ kind: "dismiss", id: imagesId }]);
  video.setPhase(videoId, "queued");
  assert.equal(shown().at(-1)?.options?.id, videoId, "the Video toast went with the Images one");
});

test("the load takes the toast over in place, and a downloaded one starts its own", () => {
  const pick = make();
  const id = pick.show();
  assert.equal(pick.take(id), id);

  calls.length = 0;
  pick.dismissAll();
  assert.deepEqual(shown(), [], "the pick kept writing to the load's toast");
  assert.equal(pick.take(id), undefined, "one toast was handed over twice");

  const next = pick.show();
  pick.setPhase(next, "downloading");
  assert.equal(pick.take(next), undefined);
});

test("a toast the user closed is not raised again by a later phase", () => {
  const pick = make();
  const id = pick.show();
  const closed = shown().at(-1)?.options?.onDismiss;
  assert.ok(closed);
  closed();

  calls.length = 0;
  pick.setPhase(id, "downloading");
  pick.setPhase(id, "waiting");
  assert.deepEqual(shown(), []);
  assert.equal(pick.take(id), undefined);
});

test("a cancelled or retired pick drops its toast", () => {
  const pick = make();
  const id = pick.show();
  calls.length = 0;
  pick.dismiss(id);
  assert.deepEqual(shown(), [{ kind: "dismiss", id }]);

  const next = pick.show();
  calls.length = 0;
  pick.dismissAll();
  assert.deepEqual(shown(), [{ kind: "dismiss", id: next }]);
  pick.dismiss(undefined);
  assert.equal(shown().length, 1, "an absent id dropped something");
});

test("every cancelled pick drops its toast on both pages", () => {
  for (const page of ["features/images/images-page.tsx", "features/video/video-page.tsx"]) {
    const lines = readSrc(page).split("\n");
    const cancels = lines.flatMap((line, i) => (line.includes("pickGuard.cancel();") ? [i] : []));
    assert.ok(cancels.length > 0, page);
    for (const i of cancels) {
      const after = lines
        .slice(i + 1, i + 4)
        .filter((line) => !line.trim().startsWith("//"))
        .join("\n");
      assert.match(after, /pickToast\.dismissAll\(\);/, `${page}:${i + 1}`);
    }
  }
});

