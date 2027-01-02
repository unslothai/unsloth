// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { CheckFormatResponse } from "../types/datasets";

const LABELS: Record<string, string> = {
  alpaca: "Alpaca",
  audio: "Audio with text",
  chatml: "ChatML",
  custom_heuristic: "Columns matched by their names",
  pretokenized: "Already tokenized",
  raw: "Raw Text",
  sharegpt: "ShareGPT",
  sharegpt_with_images: "Chats with a picture column",
  simple_image_text: "Pictures with text",
  unknown: "Not recognized",
  video_text: "Videos with text",
  vlm_messages: "Chats with pictures or videos inside",
  vlm_messages_llava: "Chats with a picture column",
  vlm_messages_own_pictures: "Chats with pictures inside",
};

type Checked = Pick<
  CheckFormatResponse,
  | "detected_format"
  | "chat_column"
  | "detected_image_column"
  | "detected_text_column"
>;

export function datasetFormatLabel(format: string | null | undefined): string {
  return format ? (LABELS[format] ?? "Recognized") : "--";
}

export function datasetReadyDetail(data: Checked): string {
  const format = data.detected_format;
  const chats = data.chat_column
    ? `the chats of the column ${data.chat_column}`
    : "the chats";
  const pictures = data.detected_image_column;
  if (format === "vlm_messages_own_pictures") {
    return `The pictures are inside ${chats}.`;
  }
  if (format === "vlm_messages") {
    return `The pictures or videos are inside ${chats}.`;
  }
  if (format === "sharegpt_with_images" || format === "vlm_messages_llava") {
    return pictures
      ? `The pictures of ${chats} are in the column ${pictures}.`
      : `The pictures of ${chats} are in a column of their own.`;
  }
  if (format === "simple_image_text" && pictures && data.detected_text_column) {
    return `The pictures are in the column ${pictures} and their text is in the column ${data.detected_text_column}.`;
  }
  if (format === "chatml" && data.chat_column) {
    return `The chats are in the column ${data.chat_column}.`;
  }
  return `Recognized as: ${datasetFormatLabel(format)}. You do not need to assign the columns.`;
}
