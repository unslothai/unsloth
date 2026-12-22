// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import type { PercentBox } from "@/features/chat/utils/document-annotations";

const MAX_SIDE = 1600;
export const MAX_PICTURES = 5;

export type PictureMark = { number: number; box: PercentBox };

function sourceOf(surface: Element): { source: CanvasImageSource; width: number; height: number } | null {
  if (surface instanceof HTMLCanvasElement) return { source: surface, width: surface.width, height: surface.height };
  if (!(surface instanceof HTMLImageElement) || !surface.complete) return null;
  const { width, height } = surface.naturalWidth > 0 ? { width: surface.naturalWidth, height: surface.naturalHeight } : surface.getBoundingClientRect();
  return { source: surface, width, height };
}

const PROBE_SIDE = 240;
const DRAWN_SHARE = 0.004;

export function drawsBeyondText(canvas: HTMLCanvasElement, area: DOMRect, texts: readonly DOMRect[]): boolean {
  const page = canvas.getBoundingClientRect();
  const [left, top] = [Math.max(area.left, page.left), Math.max(area.top, page.top)];
  const [width, height] = [Math.min(area.right, page.right) - left, Math.min(area.bottom, page.bottom) - top];
  if (!(width >= 1 && height >= 1)) return false;
  const scale = Math.min(1, PROBE_SIDE / Math.max(width, height));
  const probe = document.createElement("canvas");
  probe.width = Math.max(1, Math.round(width * scale));
  probe.height = Math.max(1, Math.round(height * scale));
  const context = probe.getContext("2d", { willReadFrequently: true });
  if (!context) return false;
  const [across, down] = [canvas.width / page.width, canvas.height / page.height];
  context.drawImage(canvas, (left - page.left) * across, (top - page.top) * down, width * across, height * down, 0, 0, probe.width, probe.height);
  for (const text of texts) {
    const room = text.height * 0.3 + 1;
    context.clearRect((text.left - left - room) * scale, (text.top - top - room) * scale, (text.width + room * 2) * scale, (text.height + room * 2) * scale);
  }
  return drawnShare(context.getImageData(0, 0, probe.width, probe.height).data) > DRAWN_SHARE;
}

export function drawnShare(pixels: ArrayLike<number>): number {
  const counts = new Map<number, number>();
  let opaque = 0;
  for (let at = 0; at < pixels.length; at += 4) {
    if (pixels[at + 3]! < 255) continue;
    opaque++;
    const color = ((pixels[at]! >> 5) << 6) | ((pixels[at + 1]! >> 5) << 3) | (pixels[at + 2]! >> 5);
    counts.set(color, (counts.get(color) ?? 0) + 1);
  }
  return opaque === 0 ? 0 : 1 - Math.max(...counts.values()) / opaque;
}

const toBlob = (canvas: HTMLCanvasElement) =>
  new Promise<Blob | null>((resolve) => {
    try {
      canvas.toBlob(resolve, "image/png");
    } catch {
      resolve(null);
    }
  });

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

export function pictureName(file: string, page?: number): string {
  const base = file.replace(/\.[^./\\]{1,8}$/, "").replace(/[/\\:*?"<>|\r\n]+/g, " ").trim().slice(0, 80) || "picture";
  return `${base}${page ? ` page ${page}` : ""} marked.png`;
}
