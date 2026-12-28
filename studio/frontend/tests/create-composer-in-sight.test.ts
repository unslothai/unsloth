// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { createShell } from "./helpers/create-shell.ts";
import { handler } from "./helpers/page-code.ts";

const IMAGES = "features/images/images-page.tsx";
const VIDEO = "features/video/video-page.tsx";

type Handler = (...args: unknown[]) => unknown;

/** All favorites are open, then the page does this. */
function fromFavorites(
  path: string,
  name: string,
  args: unknown[],
  kind: "image" | "video" | null = null,
) {
  const { store, view } = createShell();
  view.getState().setFavorites(true);
  view.getState().setFavoriteKind(kind);
  const scope = {
    showComposer: store.showComposer,
    useCreateView: view,
    stageShown: false,
    prompts: { create: "" },
    madeByHand: () => false,
  };
  handler<Handler>(path, name, scope)(...args);
  return view.getState().favorites;
}

const example = { prompt: "a cat", style: "soft light", size: [1, 1] };

test("what is put in the composer from all favorites brings the composer back", () => {
  assert.equal(
    fromFavorites(IMAGES, "takeExample", [example, "prompt"]),
    false,
  );
  assert.equal(fromFavorites(IMAGES, "takeExample", [example, "style"]), false);
  assert.equal(
    fromFavorites(IMAGES, "restoreSettings", [
      { guidance: 1, prompt: "a cat" },
    ]),
    false,
  );
  assert.equal(
    fromFavorites(VIDEO, "holdStart", [{ dataUrl: "data:," }, "continue"]),
    false,
  );
  assert.equal(
    fromFavorites(VIDEO, "restoreSettings", [{ prompt: "a boat" }]),
    false,
  );
  assert.equal(fromFavorites(VIDEO, "dropPicture", ["start", {}]), false);
});

test("one kind of favorites has the composer under it, and stays open", () => {
  assert.equal(
    fromFavorites(IMAGES, "takeExample", [example, "prompt"], "image"),
    true,
  );
  assert.equal(
    fromFavorites(
      VIDEO,
      "holdStart",
      [{ dataUrl: "data:," }, "continue"],
      "video",
    ),
    true,
  );
});
