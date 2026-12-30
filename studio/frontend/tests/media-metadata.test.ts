// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LibraryItem } from "../src/features/library/api.ts";
import {
	buildMediaMetadataLine,
	buildMediaViewerMeta,
	formatMediaModelName,
	formatMediaTimestamp,
	getLibraryItemMetadata,
} from "../src/lib/media-metadata.ts";
import {
	type Props,
	jsxRuntime,
	open,
	react,
} from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const MEDIA_METADATA_EXPORTS = {
	buildMediaMetadataLine,
	buildMediaViewerMeta,
	formatMediaModelName,
	formatMediaTimestamp,
	getLibraryItemMetadata,
};

const BOTTOM_2_5_RE = /\bbottom-2\.5\b/;
const BOTTOM_3_RE = /\bbottom-3\b/;
const BOTTOM_10_RE = /\bbottom-10\b/;
const TOP_2_5_RE = /\btop-2\.5\b/;
const FLUX_FP8_RE = /FLUX\.1-dev \(fp8\)/;
const WAN_Q6_RE = /Wan2\.2-T2V-14B \(Q6_K\)/;
const KOKORO_RE = /Kokoro-82M/;
const SHOW_METADATA_LABEL_RE = /label: "Show metadata"/;
const SHOW_METADATA_STATE_RE = /showMetadata/;
const CLIP_DETAILS_TS_RE = /formatMediaTimestamp\(item\.createdAt,\s*locale\)/;
const SINGLE_STAGE_META_RE = /buildMediaMetadataLine\(/;

function makeItem(overrides: Partial<LibraryItem> = {}): LibraryItem {
	return {
		id: "image:img1",
		name: "sunset.png",
		source: "generated",
		contentType: "image/png",
		sizeBytes: 2048,
		createdAt: 1_700_000_000_000,
		updatedAt: 1_700_000_000_000,
		fileUrl: "/api/inference/images/gallery/img1/file",
		threadId: null,
		threadTitle: null,
		textOnly: false,
		favorite: false,
		folderId: null,
		openedAt: null,
		model: null,
		media: {
			width: 1024,
			height: 1024,
			durationS: null,
			prompt: "Sunset over mountains",
			model: "black-forest-labs/FLUX.1-dev",
			quant: "fp8",
		},
		...overrides,
	};
}

test("formatMediaModelName extracts basename and avoids duplicate quant suffixes", () => {
	assert.equal(formatMediaModelName(null), "");
	assert.equal(formatMediaModelName("   "), "");
	assert.equal(
		formatMediaModelName("black-forest-labs/FLUX.1-dev"),
		"FLUX.1-dev",
	);
	assert.equal(
		formatMediaModelName("/models/custom/Wan2.2-T2V-14B", "Q4_K_M"),
		"Wan2.2-T2V-14B (Q4_K_M)",
	);
	assert.equal(
		formatMediaModelName("unsloth/flux-q4_k_m-GGUF", "Q4_K_M"),
		"flux-q4_k_m-GGUF",
	);
});

test("formatMediaTimestamp formats epoch seconds, milliseconds, and ISO strings", () => {
	assert.equal(formatMediaTimestamp(null), "");
	assert.equal(formatMediaTimestamp(0), "");
	assert.equal(formatMediaTimestamp(-5), "");
	assert.equal(formatMediaTimestamp(""), "");
	assert.equal(formatMediaTimestamp("not-a-date"), "");

	const expected = new Intl.DateTimeFormat("en-US", {
		dateStyle: "medium",
		timeStyle: "short",
	}).format(new Date(1_700_000_000 * 1000));
	assert.equal(formatMediaTimestamp(1_700_000_000, "en-US"), expected);
	assert.equal(formatMediaTimestamp(1_700_000_000_000, "en-US"), expected);
	assert.equal(formatMediaTimestamp("1700000000", "en-US"), expected);

	const iso = "2026-05-01T14:30:00.000Z";
	const expectedIso = new Intl.DateTimeFormat("en-US", {
		dateStyle: "medium",
		timeStyle: "short",
	}).format(new Date(iso));
	assert.equal(formatMediaTimestamp(iso, "en-US"), expectedIso);
});

test("getLibraryItemMetadata resolves model, quant, and createdAt across image, video, and audio", () => {
	assert.deepEqual(getLibraryItemMetadata(null), {
		model: null,
		quant: null,
		createdAt: null,
	});

	const image = makeItem();
	assert.deepEqual(getLibraryItemMetadata(image), {
		model: "black-forest-labs/FLUX.1-dev",
		quant: "fp8",
		createdAt: 1_700_000_000_000,
	});

	const audio = makeItem({
		id: "audio:clip1",
		media: {
			width: null,
			height: null,
			durationS: 4.5,
			prompt: "Hello",
			model: "   ",
			quant: null,
		},
		audio: {
			workflow: "speak",
			role: "output",
			groupId: null,
			durationS: 4.5,
			model: "hexgrad/Kokoro-82M",
			mode: null,
			variation: null,
		},
	});
	assert.deepEqual(getLibraryItemMetadata(audio), {
		model: "hexgrad/Kokoro-82M",
		quant: null,
		createdAt: 1_700_000_000_000,
	});
});

test("buildMediaMetadataLine and buildMediaViewerMeta omit empty parts cleanly", () => {
	assert.equal(buildMediaMetadataLine(null, null), "");
	assert.equal(
		buildMediaMetadataLine("org/FLUX.2-klein", 1_700_000_000, "fp8", "en-US"),
		`FLUX.2-klein (fp8) · ${formatMediaTimestamp(1_700_000_000, "en-US")}`,
	);
	assert.equal(
		buildMediaViewerMeta(
			["Generated", "1024 × 1024", null],
			"org/FLUX.2-klein",
			1_700_000_000,
			null,
			"en-US",
		),
		`Generated · 1024 × 1024 · FLUX.2-klein · ${formatMediaTimestamp(1_700_000_000, "en-US")}`,
	);
});

test("useCreateView defaults showMetadata to true, persists toggles, and preserves v4 migration", async () => {
	const stored = new Map<string, string>();
	const localStorage = {
		getItem: (key: string) => stored.get(key) ?? null,
		setItem: (key: string, value: string) => {
			stored.set(key, value);
		},
		removeItem: (key: string) => {
			stored.delete(key);
		},
	};
	Object.assign(globalThis, { localStorage, window: { localStorage } });

	const real = {
		react: {},
		zustand: await import("zustand"),
		"zustand/middleware": await import("zustand/middleware"),
		"@/lib/strip-selection": await import("../src/lib/strip-selection.ts"),
		"./wall-sort": await import("../src/features/create/wall-sort.ts"),
	};
	const visit = () =>
		loadWithStubs<typeof import("../src/features/create/create-store.ts")>(
			new URL("../src/features/create/create-store.ts", import.meta.url),
			real,
		).useCreateView.getState();

	const key = "unsloth_create_view";
	stored.set(
		key,
		JSON.stringify({ state: { toolMenu: "closed" }, version: 4 }),
	);
	assert.equal(visit().showMetadata, true);

	visit().setShowMetadata(false);
	assert.equal(visit().showMetadata, false);
	assert.equal(JSON.parse(stored.get(key) ?? "{}").state.showMetadata, false);

	visit().setShowMetadata(true);
	assert.equal(visit().showMetadata, true);
	assert.equal(JSON.parse(stored.get(key) ?? "{}").state.showMetadata, true);
});

test("WallControls exposes Show metadata toggle across images, video, audio, and favorites", async () => {
	const { view, load } = createShell();
	const { WallControls } =
		load<Record<string, (props: Props) => unknown>>("create-layout.tsx");

	for (const kind of ["images", "video", "audio"] as const) {
		view.getState().setFavorites(false);
		view.getState().setShowMetadata(true);
		const page = open(WallControls, () => ({ kind }));
		await page.settle();
		const toggles = page.find("StripMenu")[0].props.toggles as Array<{
			label: string;
			checked: boolean;
			onChange: (on: boolean) => void;
		}>;
		const toggle = toggles.find((entry) => entry.label === "Show metadata");
		assert.ok(toggle, `Show metadata toggle missing for ${kind}`);
		assert.equal(toggle.checked, true);
		toggle.onChange(false);
		assert.equal(view.getState().showMetadata, false);
	}

	view.getState().setFavorites(true);
	view.getState().setShowMetadata(false);
	const favPage = open(WallControls, () => ({ kind: "images" }));
	await favPage.settle();
	const favToggles = favPage.find("StripMenu")[0].props.toggles as Array<{
		label: string;
		checked: boolean;
		onChange: (on: boolean) => void;
	}>;
	const favToggle = favToggles.find((entry) => entry.label === "Show metadata");
	assert.ok(favToggle);
	assert.equal(favToggle.checked, false);
	favToggle.onChange(true);
	assert.equal(view.getState().showMetadata, true);
});

test("MediaWall renders MediaMetadataOverlay on image, video, and audio tiles and respects showMetadata", async () => {
	const imageItem = makeItem();
	const videoItem = makeItem({
		id: "video:vid1",
		name: "waves.mp4",
		contentType: "video/mp4",
		fileUrl: "/api/inference/video/gallery/vid1/file",
		media: {
			width: 1280,
			height: 720,
			durationS: 5,
			prompt: "Ocean waves",
			model: "Wan-AI/Wan2.2-T2V-14B",
			quant: "Q6_K",
		},
	});
	const audioItem = makeItem({
		id: "audio:aud1",
		name: "hello.wav",
		contentType: "audio/wav",
		fileUrl: "/api/inference/audio/gallery/aud1/file",
		media: {
			width: null,
			height: null,
			durationS: 3,
			prompt: "Hello world",
			model: "hexgrad/Kokoro-82M",
			quant: null,
		},
		audio: {
			workflow: "speak",
			role: "output",
			groupId: null,
			durationS: 3,
			model: "hexgrad/Kokoro-82M",
			mode: null,
			variation: null,
		},
	});

	const { wallItems, wallStacks } = await import(
		"../src/features/create/wall-items.ts"
	);
	const allItems = [imageItem, videoItem, audioItem];
	const library = {
		items: allItems,
		status: "ready",
		refresh: () => Promise.resolve(),
	};
	const useLibraryStore = Object.assign(
		(select: (state: typeof library) => unknown) => select(library),
		{ getState: () => library },
	);
	const ignore = () => undefined;
	Object.assign(globalThis, {
		window: globalThis,
		addEventListener: ignore,
		removeEventListener: ignore,
		getComputedStyle: () => ({ paddingLeft: "0", paddingRight: "0" }),
		ResizeObserver: class {
			observe = ignore;
			disconnect = ignore;
		},
	});

	const { view, load, stubs } = createShell({
		"@/components/media-metadata-badge": loadWithStubs(
			new URL("../src/components/media-metadata-badge.tsx", import.meta.url),
			{
				react,
				"react/jsx-runtime": jsxRuntime,
				"@/lib/media-metadata": MEDIA_METADATA_EXPORTS,
				"@/lib/utils": {
					cn: (...names: unknown[]) => names.filter(Boolean).join(" "),
				},
			},
		),
		"@/features/library/store": { useLibraryStore },
		"@/features/library/hooks": {
			useLibraryThumbnail: () => ({ url: "blob:thumb", failed: false }),
			useLibraryPreviewUrl: () => ({ url: "blob:preview", retry: ignore }),
		},
		"@/features/library/audio-playback": {
			usePlayback: () => ({ track: null, playing: false, ended: false }),
			usePlaybackOf: () => "off",
		},
		"@/features/audio/simple/clip-list": {
			ClipArt: "ClipArt",
			members: (it: LibraryItem) => [it],
		},
		"@/features/audio/simple/item-wave": { useSeenSound: () => [null, null] },
		"@/features/audio/records/use-record": {
			recordKind: () => "Speech",
			recordTitle: ({ name }: LibraryItem) => name,
		},
		"@/hooks/use-gallery-keys": { useGalleryKeys: ignore },
		"@/lib/gallery-flags": { subscribeGalleryChanged: () => ignore },
		"./example-marks": {
			useLoadedExampleMarks: () => ({ marks: {}, loaded: true }),
		},
		"./example-viewer": {
			exampleOf: () => undefined,
			exampleKey: ({ id }: { id: string }) => `example:${id}`,
			useExampleStar: () => ({ favorite: false, toggle: ignore }),
		},
		"./wall-actions": {
			finishDeletes: ignore,
			fileIdOf: (id: string) => id.split(":")[1],
			moveOnWall: () => Promise.resolve(),
		},
		"./picture-thumbs": { thumbClass: () => "", useNearThumbnail: () => ({}) },
		"./run-viewer": { previewBlur: () => ({}), runText: () => "" },
	});
	stubs["./use-wall-stacks"] = {
		...load<object>("use-wall-stacks.ts"),
		useWallStacks: (active: boolean, kind: "image" | "video" | "audio") =>
			active ? wallStacks(wallItems(allItems, { kind }), true) : [],
	};
	stubs["@/hooks/use-strip-reorder"] = load("../../hooks/use-strip-reorder.ts");
	stubs["./single-stage"] = load("single-stage.tsx");
	const { MediaWall } = load<{ MediaWall: (props: Props) => unknown }>(
		"media-wall.tsx",
	);

	const mountGrid = async (kind: "image" | "video" | "audio") => {
		let active = false;
		const page = open(MediaWall, () => ({
			active,
			kind,
			pending: [],
			empty: null,
		}));
		await page.settle();
		for (const box of page.find("div", { "data-testid": "media-wall" })) {
			box.props.ref.current ??= {
				offsetWidth: 800,
				clientWidth: 800,
				clientHeight: 600,
				scrollTop: 0,
				style: { setProperty: ignore },
				closest: () => null,
				scrollTo: ignore,
			};
		}
		active = true;
		await page.settle();
		await page.settle();
		return page;
	};

	// Grid image tile: metadata overlay visible at bottom-left, hides when showMetadata=false.
	view.getState().setSingle("image", false);
	view.getState().setShowMetadata(true);
	const imgPage = await mountGrid("image");
	const imgOverlays = imgPage.find("div", {
		"data-testid": "media-metadata-overlay",
	});
	assert.equal(imgOverlays.length, 1);
	assert.match(imgOverlays[0].props.className, BOTTOM_2_5_RE);
	assert.match(JSON.stringify(imgOverlays[0]), FLUX_FP8_RE);

	view.getState().setShowMetadata(false);
	await imgPage.settle();
	assert.equal(
		imgPage.find("div", { "data-testid": "media-metadata-overlay" }).length,
		0,
	);

	// Grid video tile with duration: stacked above TileFoot (bottom-10).
	view.getState().setSingle("video", false);
	view.getState().setShowMetadata(true);
	const vidGridPage = await mountGrid("video");
	const vidGridOverlays = vidGridPage.find("div", {
		"data-testid": "media-metadata-overlay",
	});
	assert.equal(vidGridOverlays.length, 1);
	assert.match(vidGridOverlays[0].props.className, BOTTOM_10_RE);
	assert.match(JSON.stringify(vidGridOverlays[0]), WAN_Q6_RE);

	// Single-view video tile with native controls: top-center (clear of bottom video controls).
	view.getState().setSingle("video", true);
	const vidSinglePage = open(MediaWall, () => ({
		active: true,
		kind: "video",
		pending: [],
		empty: null,
	}));
	await vidSinglePage.settle();
	const vidSingleOverlays = vidSinglePage.find("div", {
		"data-testid": "media-metadata-overlay",
	});
	assert.equal(vidSingleOverlays.length, 1);
	assert.match(vidSingleOverlays[0].props.className, TOP_2_5_RE);

	// Single-view image tile: bottom-left (no native video controls or TileFoot).
	view.getState().setSingle("image", true);
	const imgSinglePage = open(MediaWall, () => ({
		active: true,
		kind: "image",
		pending: [],
		empty: null,
	}));
	await imgSinglePage.settle();
	const imgSingleOverlays = imgSinglePage.find("div", {
		"data-testid": "media-metadata-overlay",
	});
	assert.equal(imgSingleOverlays.length, 1);
	assert.match(imgSingleOverlays[0].props.className, BOTTOM_3_RE);

	// Audio wall tile (SoundTile): shows model + timestamp and hides when toggled off.
	view.getState().setShowMetadata(true);
	const audioPage = await mountGrid("audio");
	const audioOverlays = audioPage.find("span", {
		"data-testid": "media-metadata-overlay",
	});
	assert.equal(audioOverlays.length, 1);
	assert.match(JSON.stringify(audioOverlays[0]), KOKORO_RE);

	view.getState().setShowMetadata(false);
	await audioPage.settle();
	assert.equal(
		audioPage.find("span", { "data-testid": "media-metadata-overlay" }).length,
		0,
	);
});

test("LibraryPreview enriches viewer meta with model, quant, and timestamp for generated media", async () => {
	const names = new Proxy(
		{},
		{ get: (_target, name: string) => name, has: () => true },
	);
	const fileKind = await import("../src/features/library/file-kind.ts");
	const fileName = await import("../src/features/library/file-name.ts");
	const known: Record<string, unknown> = {
		react,
		"react/jsx-runtime": jsxRuntime,
		"@tanstack/react-router": { useBlocker: () => undefined },
		"@/i18n": {
			useLocale: () => "en-US",
			useT: () => (key: string) => key,
		},
		"@/lib/time-format": { useTimeFormat: () => "system" },
		"@/lib/utils": { cn: () => "" },
		"@/lib/toast": { toast: { error: () => undefined } },
		"@/lib/media-metadata": MEDIA_METADATA_EXPORTS,
		"@/components/file-viewer": {
			DocumentView: "DocumentView",
			documentKind: () => null,
			isMarkdown: () => false,
			sheetDelimiter: () => null,
		},
		"../api": {
			errorMessage: String,
			fetchLibraryText: () => Promise.resolve({ text: "", truncated: false }),
			fetchLibraryThumbnail: () => Promise.resolve(null),
			writeLibraryText: () => Promise.resolve(),
			addLibraryItemToProject: () => Promise.resolve({ already: false }),
		},
		"../file-kind": fileKind,
		"../file-name": fileName,
		"../format": {
			formatCardTime: () => "CardTime",
			formatSize: () => "2 KB",
		},
		"../hooks": {
			useLibraryDocument: () => ({ file: null, error: null }),
			useLibraryPreviewUrl: () => ({
				url: "blob:preview",
				error: null,
				retry: () => false,
			}),
		},
		"../origin": { useLibraryOrigin: () => () => null },
		"../reveal": { canReveal: () => false, useRevealLabel: () => null },
	};
	const { LibraryPreview } = loadWithStubs<{
		LibraryPreview: (props: Props) => unknown;
	}>(
		new URL(
			"../src/features/library/components/library-preview.tsx",
			import.meta.url,
		),
		new Proxy(known, {
			has: () => true,
			get: (_target, path: string) => known[path] ?? names,
		}),
	);

	let current: LibraryItem | null = makeItem();
	const page = open(LibraryPreview, () => ({
		item: current,
		pictures: [],
		onOpenChange: () => undefined,
		onRename: () => undefined,
		onDownload: () => undefined,
		onEdit: () => undefined,
		onChat: () => undefined,
		onToggleFavorite: () => undefined,
		onDelete: () => undefined,
		onOpenItem: () => undefined,
		onSaved: () => undefined,
		editor: () => undefined,
	}));
	await page.settle();
	const expectedTime = formatMediaTimestamp(1_700_000_000_000, "en-US");
	assert.equal(
		page.find("MediaViewer")[0].props.meta,
		`library.toolbar.generated · 2 KB · FLUX.1-dev (fp8) · ${expectedTime}`,
	);

	// Uploaded files keep standard card-time metadata without media-model formatting.
	current = makeItem({
		id: "upload:file1",
		source: "uploaded",
		media: null,
	});
	await page.settle();
	assert.equal(
		page.find("MediaViewer")[0].props.meta,
		"library.toolbar.uploaded · 2 KB · CardTime",
	);
});

test("audio filter menu, clip details, and single-stage strip wire media metadata", () => {
	const audioFilter = readSrc("features/audio/simple/filter.tsx");
	const clipDetails = readSrc("features/audio/simple/clip-details.tsx");
	const singleStage = readSrc("features/create/single-stage.tsx");

	assert.match(audioFilter, SHOW_METADATA_LABEL_RE);
	assert.match(audioFilter, SHOW_METADATA_STATE_RE);
	assert.match(clipDetails, CLIP_DETAILS_TS_RE);
	assert.match(singleStage, SINGLE_STAGE_META_RE);
});
