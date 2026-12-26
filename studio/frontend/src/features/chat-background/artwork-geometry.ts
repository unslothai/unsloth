// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { type ImageSizing, parsePosition } from "./model.ts";

export function imageBox(
	w: number,
	h: number,
	iw: number,
	ih: number,
	sizing: ImageSizing,
	position: string,
): { x: number; y: number; w: number; h: number } {
	let dw = iw,
		dh = ih;
	if (sizing === "cover" || sizing === "contain") {
		const s = (sizing === "cover" ? Math.max : Math.min)(w / iw, h / ih);
		dw = iw * s;
		dh = ih * s;
	} else if (sizing === "width") {
		dw = w;
		dh = (ih * w) / iw;
	} else if (sizing === "height") {
		dh = h;
		dw = (iw * h) / ih;
	} else if (sizing === "stretch") {
		dw = w;
		dh = h;
	}
	const [px, py] = parsePosition(position) ?? [50, 50];
	return { x: ((w - dw) * px) / 100, y: ((h - dh) * py) / 100, w: dw, h: dh };
}

// p is 0-1; leading edge = p * (box - drawn * zoom).
const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

export function dragPosition(
	p: number,
	delta: number,
	box: number,
	drawn: number,
	zoom: number,
): number {
	const span = box - drawn * zoom;
	return Math.abs(span) < 0.5 ? p : clamp01(p + delta / span);
}

/** `at` is in box px. */
export function zoomPosition(
	p: number,
	at: number,
	box: number,
	drawn: number,
	from: number,
	to: number,
): number {
	const span = box - drawn * to;
	if (Math.abs(span) < 0.5 || drawn <= 0) {
		return p;
	}
	const edge = p * (box - drawn * from);
	const along = (at - edge) / (drawn * from);
	return clamp01((at - along * drawn * to) / span);
}

export function bakeScale(blur: number, dpr: number): number {
	return Math.min(Math.max(dpr, 1), Math.max(0.25, 8 / blur));
}
