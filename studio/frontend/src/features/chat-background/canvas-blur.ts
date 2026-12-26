// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** filter: blur(sigma px) for WebKit's canvas, in place; outside the picture is transparent. */
export function blurPixels(
	pixels: Uint8ClampedArray,
	width: number,
	height: number,
	sigma: number,
): void {
	const spread = (sigma * sigma) / 3;
	const r = Math.floor((Math.sqrt(1 + 12 * spread) - 1) / 2);
	const reach = r + 1;
	const end = ((2 * r + 1) * (spread - (r * reach) / 3)) / (2 * (reach * reach - spread));
	const scale = 1 / (2 * r + 1 + 2 * end);
	const pad = 3 * reach;
	let from = new Float64Array(Math.max(width, height) + 2 * pad);
	let to = new Float64Array(from.length);

	const blurLine = (start: number, step: number, length: number) => {
		from.fill(0);
		for (let i = 0, at = start; i < length; i++, at += step) from[pad + i] = pixels[at];
		for (let box = 1; box <= 3; box++) {
			const first = box * reach;
			const last = length + 2 * pad - first;
			let sum = 0;
			for (let i = first - r; i < first + r; i++) sum += from[i];
			for (let i = first; i < last; i++) {
				sum += from[i + r];
				to[i] = (sum + end * (from[i - reach] + from[i + reach])) * scale;
				sum -= from[i - r];
			}
			[from, to] = [to, from];
		}
		for (let i = 0, at = start; i < length; i++, at += step) pixels[at] = from[pad + i];
	};

	for (let i = 0; i < pixels.length; i += 4) {
		const alpha = pixels[i + 3] / 255;
		if (alpha < 1) for (let c = i; c < i + 3; c++) pixels[c] *= alpha;
	}
	for (let y = 0; y < height; y++)
		for (let c = 0; c < 4; c++) blurLine(y * width * 4 + c, 4, width);
	for (let x = 0; x < width; x++)
		for (let c = 0; c < 4; c++) blurLine(x * 4 + c, width * 4, height);
	for (let i = 0; i < pixels.length; i += 4) {
		const alpha = pixels[i + 3] / 255;
		if (alpha > 0 && alpha < 1) for (let c = i; c < i + 3; c++) pixels[c] /= alpha;
	}
}

/** Every pixel see-through: the engine lost the picture, or there is nothing to blur. */
export function isEmptyPicture(pixels: Uint8ClampedArray): boolean {
	for (let i = 3; i < pixels.length; i += 4) if (pixels[i] !== 0) return false;
	return true;
}
