// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { useEffect, useRef, useState, type CSSProperties } from "react";
import type { ImageSizing } from "./model";
import { bakeScale, imageBox } from "./artwork-geometry";
import type { BlurJob } from "./canvas-blur.worker";
import { loadImage } from "./image";

const BACKGROUND_SIZE: Record<ImageSizing, string> = {
	cover: "cover",
	contain: "contain",
	width: "100% auto",
	height: "auto 100%",
	stretch: "100% 100%",
	original: "auto",
};
const SETTLE_MS = 160;

const canvasFilter =
	typeof CanvasRenderingContext2D !== "undefined" &&
	"filter" in CanvasRenderingContext2D.prototype;

function bakeInWorker(job: BlurJob, signal: AbortSignal): Promise<Blob | null> {
	return new Promise<Blob | null>((resolve) => {
		const worker = new Worker(new URL("./canvas-blur.worker.ts", import.meta.url), {
			type: "module",
		});
		const finish = (blob: Blob | null) => {
			worker.terminate();
			signal.removeEventListener("abort", cancel);
			resolve(blob);
		};
		const cancel = () => finish(null);
		signal.addEventListener("abort", cancel);
		worker.onerror = cancel;
		worker.onmessage = ({ data }: MessageEvent<Blob | null>) => finish(data);
		// Copied, not transferred: WebKitGTK 2.50 hands a transferred picture over empty when it paints on the GPU.
		try {
			worker.postMessage(job);
		} catch {
			cancel();
		}
		job.image.close();
	});
}

async function bake(
	url: string,
	box: { w: number; h: number },
	sizing: ImageSizing,
	position: string,
	blur: number,
	signal: AbortSignal,
): Promise<Blob | null> {
	const image = new Image();
	await loadImage(image, url);
	if (signal.aborted) return null;
	const k = bakeScale(blur, window.devicePixelRatio || 1);
	const cw = Math.max(1, Math.round(box.w * k)),
		ch = Math.max(1, Math.round(box.h * k));
	const at = imageBox(box.w, box.h, image.naturalWidth, image.naturalHeight, sizing, position);
	if (!canvasFilter) {
		const source = await createImageBitmap(image);
		if (signal.aborted) {
			source.close();
			return null;
		}
		const to = [at.x * k, at.y * k, at.w * k, at.h * k] as const;
		return bakeInWorker({ image: source, width: cw, height: ch, to, sigma: blur * k }, signal);
	}
	const plain = document.createElement("canvas");
	plain.width = cw;
	plain.height = ch;
	const pctx = plain.getContext("2d");
	if (!pctx) return null;
	pctx.imageSmoothingQuality = "high";
	pctx.drawImage(image, at.x * k, at.y * k, at.w * k, at.h * k);
	const out = document.createElement("canvas");
	out.width = cw;
	out.height = ch;
	const octx = out.getContext("2d");
	if (!octx) return null;
	octx.imageSmoothingQuality = "high";
	octx.filter = `blur(${blur * k}px)`;
	octx.drawImage(plain, 0, 0);
	plain.width = 0;
	return new Promise((resolve) => out.toBlob((blob) => {
		out.width = 0;
		resolve(blob);
	}, "image/png"));
}

type Props = {
	url: string;
	sizing: ImageSizing;
	position: string;
	zoom: number;
	blur: number;
	/** Departing frames keep the live filter rather than bake. */
	bakeable: boolean;
};

/** A baked blur costs nothing per scroll frame; the live filter stays only while a bake is pending. */
export function WallpaperArtwork({ url, sizing, position, zoom, blur, bakeable }: Props) {
	const el = useRef<HTMLDivElement>(null);
	const [size, setSize] = useState<{ w: number; h: number } | null>(null);
	const [baked, setBaked] = useState<{ key: string; url: string } | null>(null);
	const bakedUrl = useRef<string | null>(null);
	const want = bakeable && blur > 0;
	useEffect(() => {
		const node = el.current;
		if (!node || !want || typeof ResizeObserver === "undefined") return;
		let timer: ReturnType<typeof setTimeout> | undefined;
		const read = () => {
			// The box before transform: scale(zoom), which CSS applies after the filter too.
			const w = node.offsetWidth,
				h = node.offsetHeight;
			if (w > 0 && h > 0)
				setSize((s) => (s && s.w === w && s.h === h ? s : { w, h }));
		};
		const observer = new ResizeObserver(() => {
			clearTimeout(timer);
			timer = setTimeout(read, SETTLE_MS);
		});
		observer.observe(node);
		read();
		return () => {
			clearTimeout(timer);
			observer.disconnect();
		};
	}, [want]);
	const key =
		want && size
			? `${url}|${sizing}|${position}|${blur}|${size.w}x${size.h}|${window.devicePixelRatio || 1}`
			: null;
	useEffect(() => {
		if (!key || !size) return;
		const cancel = new AbortController();
		const timer = setTimeout(() => {
			bake(url, size, sizing, position, blur, cancel.signal)
				.then((blob) => {
					if (cancel.signal.aborted || !blob) return;
					const next = URL.createObjectURL(blob);
					if (bakedUrl.current) URL.revokeObjectURL(bakedUrl.current);
					bakedUrl.current = next;
					setBaked({ key, url: next });
				})
				.catch(() => undefined);
		}, SETTLE_MS);
		return () => {
			cancel.abort();
			clearTimeout(timer);
		};
	}, [key, size, url, sizing, position, blur]);
	useEffect(
		() => () => {
			if (bakedUrl.current) URL.revokeObjectURL(bakedUrl.current);
			bakedUrl.current = null;
		},
		[],
	);
	const ready = baked !== null && baked.key === key;
	const style: CSSProperties = ready
		? {
				backgroundImage: `url("${baked.url}")`,
				backgroundPosition: "0 0",
				backgroundSize: "100% 100%",
				transform: `scale(${zoom / 100})`,
				transformOrigin: position,
			}
		: {
				backgroundImage: `url("${url}")`,
				backgroundPosition: position,
				backgroundSize: BACKGROUND_SIZE[sizing],
				transform: `scale(${zoom / 100})`,
				transformOrigin: position,
				filter: blur ? `blur(${blur}px)` : undefined,
			};
	return (
		<div
			ref={el}
			className="chat-wallpaper-artwork"
			data-baked={ready || undefined}
			style={style}
		/>
	);
}
