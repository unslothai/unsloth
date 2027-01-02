// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Matches decode_b64_image in diffusion.py.
export const MAX_UPLOAD_IMAGE_SIDE = 4096;
// Matches init_image and first_frame max_length.
export const MAX_UPLOAD_DATA_URL_LENGTH = 32 * 1024 * 1024;

export type ImageSideLimit = number | ((width: number, height: number) => number);

export const referenceUploadSide = (width: number, height: number): number =>
  Math.max(width, height) > 8192 || width * height > 32_000_000 ? MAX_UPLOAD_IMAGE_SIDE : Infinity;

export function fitWithinMaxSide(
  width: number,
  height: number,
  maxSide: number,
): { width: number; height: number } | null {
  const longest = Math.max(width, height);
  if (!(width > 0 && height > 0 && longest > maxSide)) return null;
  const scale = maxSide / longest;
  return {
    width: Math.min(maxSide, Math.max(1, Math.round(width * scale))),
    height: Math.min(maxSide, Math.max(1, Math.round(height * scale))),
  };
}

/** JPEG turns transparency black. */
export function fitOutputType(dataUrl: string): "image/jpeg" | "image/png" {
  return /^data:image\/(jpeg|jpg|pjpeg)[;,]/i.test(dataUrl) ? "image/jpeg" : "image/png";
}

// The server's Pillow opens neither; a browser that shows the picture can draw it.
const needsDrawing = (dataUrl: string) => /^data:image\/(svg\+xml|hei[cf])[;,]/i.test(dataUrl);

const mustDecode = (dataUrl: string) =>
  needsDrawing(dataUrl) || /^data:image\/(jpe?g|pjpeg|png|webp|gif)[;,]/i.test(dataUrl);

/** What `toDataURL` gives, `data:,` for a canvas it cannot write too, without stopping the page. */
async function canvasDataUrl(canvas: HTMLCanvasElement, type: string): Promise<string> {
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, type, 0.92));
  return blob ? blobToDataUrl(blob) : "data:,";
}

/** A picture too long for the request goes lossy, as JPEG on white where the browser writes no WebP (Safari). */
export async function uploadDataUrl(
  canvas: HTMLCanvasElement,
  type: "image/jpeg" | "image/png" = "image/png",
): Promise<string> {
  const url = await canvasDataUrl(canvas, type);
  if (type === "image/jpeg" || url.length <= MAX_UPLOAD_DATA_URL_LENGTH) return url;
  const webp = await canvasDataUrl(canvas, "image/webp");
  if (webp.startsWith("data:image/webp")) return webp;
  const context = canvas.getContext("2d");
  if (!context) return url;
  context.globalCompositeOperation = "destination-over";
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  return canvasDataUrl(canvas, "image/jpeg");
}

export function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () =>
      typeof reader.result === "string" ? resolve(reader.result) : reject(new Error("Could not read the image"));
    reader.onerror = () => reject(reader.error ?? new Error("Could not read the image"));
    reader.readAsDataURL(blob);
  });
}

/** `redraw` leaves out what a file says besides the picture: its prompt, or where a photo was taken. */
export async function fitImageDataUrl(
  dataUrl: string,
  maxSide: ImageSideLimit,
  redraw: boolean | { width: number; height: number } = false,
): Promise<string> {
  let image: HTMLImageElement;
  try {
    image = await new Promise<HTMLImageElement>((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = dataUrl;
    });
  } catch {
    if (mustDecode(dataUrl)) throw new Error("This picture cannot be opened here. Try a JPEG or PNG.");
    return dataUrl;
  }
  const { naturalWidth: width, naturalHeight: height } = image;
  const target = typeof redraw === "object" ? redraw : { width, height };
  const limit = typeof maxSide === "number" ? maxSide : maxSide(width, height);
  const refused = needsDrawing(dataUrl) || dataUrl.length > MAX_UPLOAD_DATA_URL_LENGTH;
  const size = fitWithinMaxSide(target.width, target.height, limit) ?? (redraw || refused ? target : null);
  if (!size) return dataUrl;
  const canvas = document.createElement("canvas");
  canvas.width = size.width;
  canvas.height = size.height;
  const context = canvas.getContext("2d");
  if (!context) return dataUrl;
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, size.width, size.height);
  const fitted = await uploadDataUrl(canvas, fitOutputType(dataUrl));
  return fitted.startsWith("data:image/") ? fitted : dataUrl;
}
