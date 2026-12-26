// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { blurPixels } from "./canvas-blur";

/** `image` drawn at `to` (x, y, width, height) in a `width` x `height` picture, then blurred. */
export type BlurJob = {
	image: ImageBitmap;
	width: number;
	height: number;
	to: readonly [number, number, number, number];
	sigma: number;
};

// The encode is here too: WebKit's canvas.toBlob holds the page until the PNG is done.
async function run({ image, width, height, to, sigma }: BlurJob): Promise<Blob | null> {
	const canvas = new OffscreenCanvas(width, height);
	const ctx = canvas.getContext("2d", { willReadFrequently: true });
	if (!ctx) return null;
	ctx.imageSmoothingQuality = "high";
	ctx.drawImage(image, ...to);
	const picture = ctx.getImageData(0, 0, width, height);
	blurPixels(picture.data, width, height, sigma);
	ctx.putImageData(picture, 0, 0);
	return canvas.convertToBlob({ type: "image/png" });
}

self.onmessage = async ({ data }: MessageEvent<BlurJob>) => {
	self.postMessage(await run(data).catch(() => null));
};
