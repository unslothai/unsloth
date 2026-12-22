// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Apart from file-kind.ts, which pulls in the chat feature, so zoom.ts can use it.

export type Media = "image" | "video" | "audio";

const MAX_ZOOM = 5;
/** Pictures open fitted, so a large one needs far more than a page to reach its own pixels. */
const MAX_IMAGE_ZOOM = 32;

export function maxZoomFor(name: string, contentType: string): number {
  return mediaKind(name, contentType) === "image" ? MAX_IMAGE_ZOOM : MAX_ZOOM;
}

export function mediaKind(name: string, contentType: string): Media | null {
  if (/^image\//i.test(contentType) || /\.(png|jpe?g|gif|webp|avif|bmp|ico|svg)$/i.test(name)) return "image";
  if (/^video\//i.test(contentType) || /\.(mp4|webm|mov|m4v|ogv)$/i.test(name)) return "video";
  if (/^audio\//i.test(contentType) || /\.(mp3|wav|ogg|oga|flac|m4a|aac|opus)$/i.test(name)) return "audio";
  return null;
}
