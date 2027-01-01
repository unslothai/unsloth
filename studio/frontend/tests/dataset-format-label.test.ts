// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  datasetFormatLabel,
  datasetReadyDetail,
} from "../src/features/training/lib/dataset-format-label.ts";

test("the preview says where the pictures are", () => {
  assert.equal(
    datasetReadyDetail({
      detected_format: "vlm_messages_own_pictures",
      chat_column: "messages",
    }),
    "The pictures are inside the chats of the column messages.",
  );
});

test("no internal name of a format reaches the page", () => {
  const formats = [
    "alpaca",
    "audio",
    "chatml",
    "custom_heuristic",
    "pretokenized",
    "raw",
    "sharegpt",
    "sharegpt_with_images",
    "simple_image_text",
    "unknown",
    "video_text",
    "vlm_messages",
    "vlm_messages_llava",
    "vlm_messages_own_pictures",
    "a_format_added_later",
  ];
  for (const format of formats) {
    const shown = `${datasetFormatLabel(format)} ${datasetReadyDetail({ detected_format: format })}`;
    assert.ok(!shown.includes("_"), shown);
  }
});
