// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Odd widths of three box blurs that together read as a Gaussian of `sigma`. */
export function boxWidths(sigma: number): [number, number, number] {
	const ideal = Math.sqrt(4 * sigma * sigma + 1);
	const low = Math.floor((ideal - 1) / 2) * 2 + 1;
	const smaller = Math.round((12 * sigma * sigma - 3 * low * low - 12 * low - 9) / (-4 * low - 4));
	return [0, 1, 2].map((i) => (i < smaller ? low : low + 2)) as [number, number, number];
}

/** One box blur along each line of premultiplied RGBA; what lies outside the picture is transparent. */
function boxPass(
	from: Float32Array,
	to: Float32Array,
	lines: number,
	length: number,
	lineStep: number,
	step: number,
	width: number,
): void {
	const r = (width - 1) / 2;
	for (let line = 0; line < lines; line++) {
		for (let c = 0; c < 4; c++) {
			const at = line * lineStep + c;
			let sum = 0;
			for (let i = 0; i < Math.min(r, length); i++) sum += from[at + i * step];
			for (let i = 0; i < length; i++) {
				if (i + r < length) sum += from[at + (i + r) * step];
				if (i - r - 1 >= 0) sum -= from[at + (i - r - 1) * step];
				to[at + i * step] = sum / width;
			}
		}
	}
}

/**
 * `filter: blur(sigma px)` for canvas pixels, for engines whose canvas has no `filter` (WebKit).
 * `rest` runs between the passes, so a large picture does not hold the page.
 */
export async function blurPixels(
	pixels: Uint8ClampedArray,
	width: number,
	height: number,
	sigma: number,
	rest: () => Promise<void>,
): Promise<void> {
	const widths = boxWidths(sigma);
	// What a pass spreads over the border counts in the next one, so the work has a margin.
	const margin = widths.reduce((sum, w) => sum + (w - 1) / 2, 0);
	const w = width + 2 * margin;
	const h = height + 2 * margin;
	const a = new Float32Array(w * h * 4);
	const b = new Float32Array(w * h * 4);
	const start = (y: number) => ((y + margin) * w + margin) * 4;
	for (let y = 0, i = 0; y < height; y++) {
		for (let at = start(y), end = at + width * 4; at < end; at += 4, i += 4) {
			const alpha = pixels[i + 3] / 255;
			a[at] = pixels[i] * alpha;
			a[at + 1] = pixels[i + 1] * alpha;
			a[at + 2] = pixels[i + 2] * alpha;
			a[at + 3] = pixels[i + 3];
		}
	}
	for (const box of widths) {
		if (box < 2) continue;
		boxPass(a, b, h, w, w * 4, 4, box);
		await rest();
		boxPass(b, a, w, h, 4, w * 4, box);
		await rest();
	}
	for (let y = 0, i = 0; y < height; y++) {
		for (let at = start(y), end = at + width * 4; at < end; at += 4, i += 4) {
			const alpha = a[at + 3] / 255;
			pixels[i] = alpha > 0 ? a[at] / alpha : 0;
			pixels[i + 1] = alpha > 0 ? a[at + 1] / alpha : 0;
			pixels[i + 2] = alpha > 0 ? a[at + 2] / alpha : 0;
			pixels[i + 3] = a[at + 3];
		}
	}
}
