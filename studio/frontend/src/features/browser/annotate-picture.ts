// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Copies of the pictures and pages areas are marked on, sent with the numbered marks drawn on them.

import type { PercentBox } from "@/features/chat/utils/document-annotations";

const MAX_SIDE = 1600;
/** Pages of one message that go as pictures; marks on more keep their position only. */
export const MAX_PICTURES = 5;

export type PictureMark = { number: number; box: PercentBox };

/** The picture inside an element an area was marked on: an image, or a drawn PDF page. */
function sourceOf(surface: Element): { source: CanvasImageSource; width: number; height: number } | null {
  if (surface instanceof HTMLCanvasElement) return { source: surface, width: surface.width, height: surface.height };
  if (!(surface instanceof HTMLImageElement) || !surface.complete) return null;
  // An SVG without a size of its own has no natural one.
  const { width, height } = surface.naturalWidth > 0 ? { width: surface.naturalWidth, height: surface.naturalHeight } : surface.getBoundingClientRect();
  return { source: surface, width, height };
}

const toBlob = (canvas: HTMLCanvasElement) =>
  new Promise<Blob | null>((resolve) => {
    try {
      canvas.toBlob(resolve, "image/png");
    } catch {
      // Another site's picture can be shown but not read.
      resolve(null);
    }
  });

/** A copy no larger than a model needs; null when there is no picture to read. */
export async function copyPicture(surface: Element): Promise<Blob | null> {
  const picture = sourceOf(surface);
  if (!picture || picture.width < 1 || picture.height < 1) return null;
  const scale = Math.min(1, MAX_SIDE / Math.max(picture.width, picture.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(picture.width * scale));
  canvas.height = Math.max(1, Math.round(picture.height * scale));
  const context = canvas.getContext("2d");
  if (!context) return null;
  // Transparent parts turn black in models that drop the alpha channel.
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(picture.source, 0, 0, canvas.width, canvas.height);
  return toBlob(canvas);
}

// Copied as they are marked: a page scrolled away is gone by the time its marks are sent.
const MAX_KEPT = 16;
const kept = new Map<string, Promise<Blob | null>>();

export function keepPicture(key: string, place: string, copy: Promise<Blob | null>): void {
  const id = `${key} ${place}`;
  kept.delete(id);
  kept.set(id, copy.catch(() => null));
  for (const oldest of kept.keys()) {
    if (kept.size <= MAX_KEPT) break;
    kept.delete(oldest);
  }
}

export const keptPicture = (key: string, place: string): Promise<Blob | null> => kept.get(`${key} ${place}`) ?? Promise.resolve(null);

/** The copy with each mark's box and number drawn on it. */
export async function drawMarks(copy: Blob, marks: readonly PictureMark[], color: string): Promise<Blob | null> {
  const picture = await createImageBitmap(copy);
  const canvas = document.createElement("canvas");
  canvas.width = picture.width;
  canvas.height = picture.height;
  const context = canvas.getContext("2d");
  if (!context) return null;
  context.drawImage(picture, 0, 0);
  picture.close();
  const unit = Math.max(1, Math.max(canvas.width, canvas.height) / 800);
  const radius = Math.min(13 * unit, canvas.width / 4, canvas.height / 4);
  for (const { box } of marks) {
    const sides = [
      (box.left / 100) * canvas.width,
      (box.top / 100) * canvas.height,
      (box.width / 100) * canvas.width,
      (box.height / 100) * canvas.height,
    ] as const;
    for (const [style, width] of [["#fff", 4], [color, 2]] as const) {
      context.strokeStyle = style;
      context.lineWidth = width * unit;
      context.strokeRect(...sides);
    }
  }
  // Above every box, so none crosses a number.
  for (const { number, box } of marks) {
    const x = Math.min(canvas.width - radius, Math.max(radius, ((box.left + box.width) / 100) * canvas.width));
    const y = Math.min(canvas.height - radius, Math.max(radius, (box.top / 100) * canvas.height));
    context.beginPath();
    context.arc(x, y, radius, 0, Math.PI * 2);
    context.fillStyle = color;
    context.fill();
    context.strokeStyle = "#fff";
    context.lineWidth = 2 * unit;
    context.stroke();
    context.fillStyle = "#fff";
    context.font = `600 ${radius * 1.1}px system-ui, sans-serif`;
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(String(number), x, y);
  }
  return toBlob(canvas);
}

/** "scan page 3 marked.png". */
export function pictureName(file: string, page?: number): string {
  const base = file.replace(/\.[^./\\]{1,8}$/, "").replace(/[/\\:*?"<>|\r\n]+/g, " ").trim().slice(0, 80) || "picture";
  return `${base}${page ? ` page ${page}` : ""} marked.png`;
}
