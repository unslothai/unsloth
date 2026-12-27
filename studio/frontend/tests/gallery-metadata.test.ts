// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";
import * as zustandMiddleware from "zustand/middleware";

import { currentDay as libraryCurrentDay } from "../src/features/library/format.ts";
import { formatFullMessageDate } from "../src/lib/format-message-date.ts";
import {
  buildGalleryMetadataDisplay,
  formatCardTime,
  formatGalleryModelName,
  normalizeGalleryTimestamp,
} from "../src/lib/gallery-metadata.ts";
import {
  currentDay,
  setTimeFormat,
  setTimeZone,
} from "../src/lib/time-format.ts";
import {
  installLocalStorageFake,
  readSrc,
  registerBundlerResolver,
} from "./helpers/kit.ts";
import {
  type StubElement,
  loadWithStubs,
  stubJsxRuntime,
} from "./helpers/module-stubs.ts";

registerBundlerResolver();
const { audioModelLabel } = await import(
  "../src/features/audio/audio-workspace-utils.ts"
);
const { store, storage } = installLocalStorageFake();

test.beforeEach(() => {
  store.clear();
  setTimeFormat("12h");
  setTimeZone(undefined);
});

function textContent(node: unknown): string {
  if (node === null || node === undefined || typeof node === "boolean") {
    return "";
  }
  if (typeof node === "string" || typeof node === "number") {
    return String(node);
  }
  if (Array.isArray(node)) {
    return node.map(textContent).join("");
  }
  if (typeof node === "object" && "props" in node) {
    const props = (node as StubElement).props;
    return textContent(props.children);
  }
  return "";
}

test("normalizeGalleryTimestamp handles Unix seconds, Unix ms, numeric strings, ISO strings, and invalid inputs", () => {
  const sec = 1765310400; // 2025-12-09T20:00:00Z
  const ms = sec * 1000;

  assert.equal(normalizeGalleryTimestamp(sec), ms);
  assert.equal(normalizeGalleryTimestamp(1765310400.42), 1765310400420);
  assert.equal(normalizeGalleryTimestamp(ms), ms);
  assert.equal(normalizeGalleryTimestamp(String(sec)), ms);
  assert.equal(normalizeGalleryTimestamp(`  ${ms}  `), ms);
  assert.equal(
    normalizeGalleryTimestamp("2026-12-09T20:00:00Z"),
    Date.parse("2026-12-09T20:00:00Z"),
  );
  assert.equal(
    normalizeGalleryTimestamp("2026-12-09T22:00:00+02:00"),
    Date.parse("2026-12-09T20:00:00Z"),
  );

  // Negative/zero numbers, signed numeric strings, and invalid values must never fall back to Date.parse()
  for (const invalid of [
    null,
    undefined,
    "",
    "   ",
    0,
    -1,
    -1765310400,
    "0",
    "-0",
    "+0",
    "-100",
    "-1765310400.5",
    Number.NaN,
    Number.POSITIVE_INFINITY,
    Number.NEGATIVE_INFINITY,
    "not-a-date",
  ]) {
    assert.equal(
      normalizeGalleryTimestamp(invalid),
      null,
      `expected null for ${String(invalid)}`,
    );
  }
});

test("formatGalleryModelName and buildGalleryMetadataDisplay shorten models and omit missing fields cleanly", () => {
  assert.equal(
    formatGalleryModelName("unsloth/FLUX.2-klein-4B-GGUF"),
    "FLUX.2-klein-4B",
  );
  assert.equal(
    formatGalleryModelName("Tongyi-MAI/Z-Image-Turbo"),
    "Z-Image-Turbo",
  );
  assert.equal(
    formatGalleryModelName("C:\\models\\z-image-Q4_K_M.gguf"),
    "z-image-Q4_K_M",
  );
  assert.equal(formatGalleryModelName("/models/wan2.2-gguf"), "wan2.2");
  assert.equal(formatGalleryModelName(""), "");
  assert.equal(formatGalleryModelName("   "), "");
  assert.equal(formatGalleryModelName(".gguf"), "");
  assert.equal(formatGalleryModelName("-gguf"), "");

  // audioModelLabel("") must not produce a fake fallback, and whitespace becomes null
  assert.equal(audioModelLabel(""), "");
  const emptyAudioDisplay = buildGalleryMetadataDisplay({
    model: "",
    modelLabel: audioModelLabel(""),
    createdAt: "2026-12-09T20:00:00Z",
    locale: "en",
    now: Date.parse("2026-12-09T21:00:00Z"),
  });
  assert.equal(emptyAudioDisplay.modelText, null);
  assert.ok(emptyAudioDisplay.timeText);

  const whitespaceAudioDisplay = buildGalleryMetadataDisplay({
    model: "   ",
    modelLabel: audioModelLabel("   "),
    createdAt: null,
    locale: "en",
  });
  assert.equal(whitespaceAudioDisplay.modelText, null);
  assert.equal(whitespaceAudioDisplay.timeText, null);
  assert.equal(whitespaceAudioDisplay.hasContent, false);
  assert.equal(whitespaceAudioDisplay.title, undefined);

  // Post-strip empty model name (e.g. ".gguf") is treated as null and never leaks into title
  const strippedEmpty = buildGalleryMetadataDisplay({
    model: ".gguf",
    createdAt: null,
    locale: "en",
  });
  assert.equal(strippedEmpty.modelText, null);
  assert.equal(strippedEmpty.hasContent, false);
  assert.equal(strippedEmpty.title, undefined);

  const strippedEmptyWithTime = buildGalleryMetadataDisplay({
    model: ".gguf",
    createdAt: "2026-12-09T20:00:00Z",
    locale: "en",
    now: Date.parse("2026-12-09T21:00:00Z"),
  });
  assert.equal(strippedEmptyWithTime.modelText, null);
  assert.ok(strippedEmptyWithTime.title);
  assert.ok(!strippedEmptyWithTime.title.includes(".gguf"));
  assert.equal(
    strippedEmptyWithTime.title,
    formatFullMessageDate(Date.parse("2026-12-09T20:00:00Z"), "en", {
      seconds: true,
    }),
  );

  // Full tooltip carries raw model + exact localized timestamp with seconds (never raw Unix float)
  const epochSec = 1765310400.75;
  const now = epochSec * 1000 + 60_000;
  const full = buildGalleryMetadataDisplay({
    model: "unsloth/FLUX.2-klein-4B-GGUF",
    createdAt: epochSec,
    locale: "en",
    now,
  });
  const expectedExact = formatFullMessageDate(
    Math.round(epochSec * 1000),
    "en",
    { seconds: true },
  );
  assert.equal(full.modelText, "FLUX.2-klein-4B");
  assert.equal(
    full.timeText,
    formatCardTime(Math.round(epochSec * 1000), "en", now),
  );
  assert.equal(full.exactTime, expectedExact);
  assert.equal(full.title, `unsloth/FLUX.2-klein-4B-GGUF · ${expectedExact}`);
  assert.ok(!full.title.includes(String(epochSec)));

  // Missing timestamp only -> no trailing separator
  const modelOnly = buildGalleryMetadataDisplay({
    model: "unsloth/LTX-2",
    createdAt: "-100",
    locale: "en",
  });
  assert.equal(modelOnly.modelText, "LTX-2");
  assert.equal(modelOnly.timeText, null);
  assert.equal(modelOnly.title, "unsloth/LTX-2");

  // Missing model only -> no leading separator
  const timeOnly = buildGalleryMetadataDisplay({
    model: null,
    createdAt: "2026-12-09T20:00:00Z",
    locale: "en",
    now: Date.parse("2026-12-09T21:00:00Z"),
  });
  assert.equal(timeOnly.modelText, null);
  assert.ok(timeOnly.timeText);
  assert.equal(
    timeOnly.title,
    formatFullMessageDate(Date.parse("2026-12-09T20:00:00Z"), "en", {
      seconds: true,
    }),
  );
});

test("GalleryItemMetadata renders tile and inline layouts, honors visible toggle, and avoids dangling separators", () => {
  const dayHookArgs: boolean[] = [];
  const { GalleryItemMetadata } = loadWithStubs<{
    GalleryItemMetadata: (props: Record<string, unknown>) => StubElement | null;
  }>(new URL("../src/components/gallery-item-metadata.tsx", import.meta.url), {
    "react/jsx-runtime": stubJsxRuntime(),
    "@/i18n": { useLocale: () => "en" },
    "@/lib/gallery-metadata": { buildGalleryMetadataDisplay },
    "@/lib/time-format": {
      useTimeFormat: () => "12h",
      useCurrentDay: (enabled = true) => {
        dayHookArgs.push(enabled);
        return "Wed Dec 09 2026 0";
      },
    },
    "@/lib/utils": {
      cn: (...parts: unknown[]) => parts.filter(Boolean).join(" "),
    },
  });

  // Tile layout: visible vs hidden vs empty
  const shownTile = GalleryItemMetadata({
    model: "unsloth/FLUX.2-klein-4B-GGUF",
    createdAt: "2026-12-09T20:00:00Z",
    layout: "tile",
    visible: true,
  });
  assert.ok(shownTile);
  assert.equal(dayHookArgs.at(-1), true);
  assert.match(textContent(shownTile), /^FLUX\.2-klein-4B/);
  assert.ok(
    String(shownTile.props.title).includes("unsloth/FLUX.2-klein-4B-GGUF · "),
  );

  assert.equal(
    GalleryItemMetadata({
      model: "unsloth/FLUX.2-klein-4B-GGUF",
      createdAt: "2026-12-09T20:00:00Z",
      layout: "tile",
      visible: false,
    }),
    null,
  );
  assert.equal(dayHookArgs.at(-1), false);

  const undatedTile = GalleryItemMetadata({
    model: "unsloth/FLUX.2-klein-4B-GGUF",
    createdAt: null,
    layout: "tile",
    visible: true,
  });
  assert.ok(undatedTile);
  assert.equal(dayHookArgs.at(-1), false);
  assert.equal(
    GalleryItemMetadata({
      model: "",
      createdAt: "-100",
      layout: "tile",
      visible: true,
    }),
    null,
  );

  // Inline layout: hidden without prefix/suffix collapses to null
  assert.equal(
    GalleryItemMetadata({
      model: "audio-cpp/kokoro-82m",
      createdAt: "2026-12-09T20:00:00Z",
      layout: "inline",
      visible: false,
    }),
    null,
  );

  // Inline layout: hidden with suffix (e.g. ClipCard status or stem count) preserves suffix without middot or title leak
  const statusOnly = GalleryItemMetadata({
    model: "audio-cpp/kokoro-82m",
    createdAt: "2026-12-09T20:00:00Z",
    suffix: "saved, waiting for the gallery",
    layout: "inline",
    visible: false,
  });
  assert.equal(textContent(statusOnly), "saved, waiting for the gallery");
  assert.equal(statusOnly?.props.title, undefined);

  // Inline layout: hidden with prefix (e.g. VariationGroupRow count) preserves prefix without middot or title leak
  const prefixOnly = GalleryItemMetadata({
    prefix: "3 variations",
    model: "audio-cpp/Yue2-3B-GGUF",
    createdAt: "2026-12-09T20:00:00Z",
    layout: "inline",
    visible: false,
  });
  assert.equal(textContent(prefixOnly), "3 variations");
  assert.equal(prefixOnly?.props.title, undefined);

  // Inline layout: hidden with extraTitle preserves extraTitle without leaking model or timestamp
  const hiddenWithExtra = GalleryItemMetadata({
    model: "audio-cpp/kokoro-82m",
    createdAt: "2026-12-09T20:00:00Z",
    suffix: "4 stems",
    extraTitle: "voice-ref.wav",
    layout: "inline",
    visible: false,
  });
  assert.equal(textContent(hiddenWithExtra), "4 stems");
  assert.equal(hiddenWithExtra?.props.title, "voice-ref.wav");

  // Inline layout: visible with missing createdAt omits middot cleanly
  const noTime = GalleryItemMetadata({
    prefix: "3 variations",
    model: "audio-cpp/Yue2-3B-GGUF",
    modelLabel: "Yue2-3B-GGUF",
    createdAt: "-5",
    layout: "inline",
    visible: true,
  });
  assert.equal(textContent(noTime), "3 variations · Yue2-3B");
});

test("buildGalleryMetadataDisplay strips GGUF suffixes from modelLabel while preserving friendly names and raw tooltips", () => {
  const createdAt = "2026-12-09T20:00:00Z";
  const expectedExact = formatFullMessageDate(Date.parse(createdAt), "en", {
    seconds: true,
  });

  const catalogAudio = buildGalleryMetadataDisplay({
    model: "audio-cpp/Yue2-3B-GGUF",
    modelLabel: "Yue2-3B-GGUF",
    createdAt,
    locale: "en",
  });
  assert.equal(catalogAudio.modelText, "Yue2-3B");
  assert.equal(catalogAudio.title, `audio-cpp/Yue2-3B-GGUF · ${expectedExact}`);

  const customAudio = buildGalleryMetadataDisplay({
    model: "custom/MusicGen-Large-GGUF",
    modelLabel: "MusicGen-Large-GGUF",
    createdAt,
    locale: "en",
  });
  assert.equal(customAudio.modelText, "MusicGen-Large");
  assert.equal(
    customAudio.title,
    `custom/MusicGen-Large-GGUF · ${expectedExact}`,
  );

  const friendlyAudio = buildGalleryMetadataDisplay({
    model: "audio-cpp/kokoro-82m",
    modelLabel: "Kokoro 82M",
    createdAt,
    locale: "en",
  });
  assert.equal(friendlyAudio.modelText, "Kokoro 82M");
  assert.equal(friendlyAudio.title, `audio-cpp/kokoro-82m · ${expectedExact}`);
});

test("ClipCard and VariationGroupRow preserve status, variation counts, and playback controls when metadata is hidden", () => {
  const { ClipCard } = loadWithStubs<{
    ClipCard: (props: Record<string, unknown>) => StubElement;
  }>(
    new URL("../src/features/audio/components/clip-card.tsx", import.meta.url),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      react: {
        useCallback: (fn: unknown) => fn,
        useRef: (initial: unknown) => ({ current: initial }),
        useState: (initial: unknown) => [initial, () => {}],
      },
      "@hugeicons/core-free-icons": { Download01Icon: "Download01Icon" },
      "@hugeicons/react": { HugeiconsIcon: "HugeiconsIcon" },
      "lucide-react": { ArrowUpIcon: "ArrowUpIcon" },
      "@/lib/play-icon": { PlayIcon: "PlayIcon" },
      "@/components/gallery-item-metadata": {
        GalleryItemMetadata: (props: Record<string, unknown>) => ({
          type: "GalleryItemMetadata",
          props,
        }),
      },
      "@/components/ui/button": { Button: "Button" },
      "@/components/ui/dropdown-menu": {
        DropdownMenuItem: "DropdownMenuItem",
        DropdownMenuSub: "DropdownMenuSub",
        DropdownMenuSubContent: "DropdownMenuSubContent",
        DropdownMenuSubTrigger: "DropdownMenuSubTrigger",
      },
      "@/components/ui/spinner": { Spinner: "Spinner" },
      "@/lib/media-control-icons": {
        PauseIcon: "PauseIcon",
        StopIcon: "StopIcon",
      },
      "@/lib/utils": {
        cn: (...parts: unknown[]) => parts.filter(Boolean).join(" "),
      },
      "../audio-workspace-utils": {
        audioModelLabel,
        formatClipDuration: () => "0:05",
      },
      "../workflows": { AUDIO_WORKFLOWS: [] },
      "./clips-card": {
        CLIP_ICON_COLUMN: "col",
        CLIP_PLAY_BUTTON: "play-btn",
        CLIPS_TITLE_INSET: "inset",
        CLIPS_TOP_ROW: "top-row",
      },
      "./waveform": { Waveform: "Waveform" },
    },
  );

  const clipTree = ClipCard({
    title: "Hello world",
    model: "audio-cpp/kokoro-82m",
    createdAt: "2026-12-09T20:00:00Z",
    durationS: 5,
    src: "blob:audio",
    peaks: [0.2, 0.5],
    onDownload: () => {},
    status: "not saved to the gallery",
    showMetadata: false,
  });
  const clipSerialized = JSON.stringify(clipTree);
  assert.ok(clipSerialized.includes('"Waveform"'));
  assert.ok(clipSerialized.includes('"Play Hello world"'));
  assert.ok(clipSerialized.includes('"suffix":"not saved to the gallery"'));
  assert.ok(clipSerialized.includes('"visible":false'));

  const { VariationGroupRow } = loadWithStubs<{
    VariationGroupRow: (props: Record<string, unknown>) => StubElement;
  }>(
    new URL(
      "../src/features/audio/components/variation-history.tsx",
      import.meta.url,
    ),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      "@hugeicons/react": { HugeiconsIcon: "HugeiconsIcon" },
      "@/components/gallery-item-metadata": {
        GalleryItemMetadata: (props: Record<string, unknown>) => ({
          type: "GalleryItemMetadata",
          props,
        }),
      },
      "@/lib/chevron-icons": {
        ChevronDownStandardIcon: "ChevronDown",
        ChevronRightStandardIcon: "ChevronRight",
      },
      "@/lib/utils": {
        cn: (...parts: unknown[]) => parts.filter(Boolean).join(" "),
      },
      "../audio-workspace-utils": {
        audioModelLabel,
        formatClipDuration: () => "0:12",
      },
      "../music/variation-groups": {
        variationLabel: (n: number) => `${n} variations`,
      },
      "./clips-card": {
        CLIP_ROW: "row",
        CLIP_ROW_ICON: "icon",
        CLIP_ROW_TILE: "tile",
        CLIPS_TITLE_INSET: "inset",
      },
    },
  );

  const variationTree = VariationGroupRow({
    clips: [
      {
        id: "1",
        prompt: "Synthwave",
        model: "audio-cpp/Yue2-3B-GGUF",
        created_at: "2026-12-09T20:00:00Z",
        duration_s: 12,
      },
      {
        id: "2",
        prompt: "Synthwave",
        model: "audio-cpp/Yue2-3B-GGUF",
        created_at: "2026-12-09T20:00:00Z",
        duration_s: 12,
      },
    ],
    open: false,
    selected: false,
    showMetadata: false,
    onToggle: () => {},
  });
  const variationSerialized = JSON.stringify(variationTree);
  assert.ok(variationSerialized.includes('"prefix":"2 variations"'));
  assert.ok(variationSerialized.includes('"visible":false'));
});

test("showGalleryMetadata defaults to true, hydrates existing v5 payloads as true, persists false, and resets", async () => {
  const loadSettingsStore = () =>
    loadWithStubs<{
      DEFAULT_LIBRARY_SETTINGS: { showGalleryMetadata: boolean };
      LIBRARY_SETTINGS_STORAGE_KEY: string;
      useLibrarySettingsStore: zustand.UseBoundStore<
        zustand.StoreApi<{
          showGalleryMetadata: boolean;
          sort: string;
          set: (patch: { showGalleryMetadata?: boolean }) => void;
          reset: () => void;
        }>
      >;
    }>(new URL("../src/features/library/settings-store.ts", import.meta.url), {
      zustand,
      "zustand/middleware": zustandMiddleware,
    });

  // Simulate an existing v5 persisted record created before showGalleryMetadata existed
  storage.setItem(
    "unsloth_library_settings",
    JSON.stringify({
      state: { sort: "name", showCardDates: false },
      version: 5,
    }),
  );
  const storeModule = loadSettingsStore();
  assert.equal(storeModule.DEFAULT_LIBRARY_SETTINGS.showGalleryMetadata, true);
  assert.equal(
    storeModule.useLibrarySettingsStore.getState().showGalleryMetadata,
    true,
  );
  assert.equal(storeModule.useLibrarySettingsStore.getState().sort, "name");

  // Disabling persists false under unsloth_library_settings and rehydrates as false
  storeModule.useLibrarySettingsStore
    .getState()
    .set({ showGalleryMetadata: false });
  assert.equal(
    storeModule.useLibrarySettingsStore.getState().showGalleryMetadata,
    false,
  );
  const persisted = JSON.parse(
    storage.getItem(storeModule.LIBRARY_SETTINGS_STORAGE_KEY) ?? "{}",
  );
  assert.equal(persisted.state.showGalleryMetadata, false);

  const rehydrated = loadSettingsStore();
  assert.equal(
    rehydrated.useLibrarySettingsStore.getState().showGalleryMetadata,
    false,
  );

  // Reset restores true
  rehydrated.useLibrarySettingsStore.getState().reset();
  assert.equal(
    rehydrated.useLibrarySettingsStore.getState().showGalleryMetadata,
    true,
  );
});

test("Images, Video, Audio, and Settings wire showGalleryMetadata while preserving controls and exclusions", () => {
  const imagesPage = readSrc("features/images/images-page.tsx");
  const videoPage = readSrc("features/video/video-page.tsx");
  const ttsWorkspace = readSrc("features/audio/pages/tts-workspace.tsx");
  const separatePage = readSrc("features/audio/pages/separate-page.tsx");
  const libraryTab = readSrc("features/settings/tabs/library-tab.tsx");
  const settingsSearch = readSrc("features/settings/settings-search.ts");
  const en = readSrc("i18n/locales/en.ts");

  // Images: metadata rendered below inner size-16 media box; pin/menu/drop-line remain inside media box
  const imageTileStart = imagesPage.indexOf("const GalleryStripTile = memo(");
  const imageTileEnd = imagesPage.indexOf(
    "export function ImagesPage(",
    imageTileStart,
  );
  const imageTile = imagesPage.slice(imageTileStart, imageTileEnd);
  assert.ok(imageTile.includes('<div className="relative size-16 shrink-0">'));
  assert.ok(imageTile.includes("<StripDropLine"));
  assert.ok(imageTile.includes("<GalleryPinBadge"));
  assert.ok(imageTile.includes("<GalleryItemMenu"));
  assert.ok(imageTile.includes("<GalleryItemMetadata"));
  const imageMetaMatch = /<\/div>\s*<GalleryItemMetadata/.exec(imageTile);
  assert.ok(imageMetaMatch);
  assert.ok(imageMetaMatch.index > imageTile.indexOf("<GalleryItemMenu"));
  assert.ok(imagesPage.includes("state.showGalleryMetadata"));
  assert.match(
    imagesPage,
    /ref=\{stripRef\}[\s\S]*?items-start[\s\S]*?overflow-y-hidden/,
  );

  // Video: metadata rendered outside TooltipTrigger below inner h-16 w-24 media box
  const videoTileStart = videoPage.indexOf("const VideoStripTile = memo(");
  const videoTileEnd = videoPage.indexOf(
    "function RecipePopover(",
    videoTileStart,
  );
  const videoTile = videoPage.slice(videoTileStart, videoTileEnd);
  assert.ok(
    videoTile.includes('<div className="relative h-16 w-24 shrink-0">'),
  );
  assert.ok(videoTile.includes("<StripDropLine"));
  assert.ok(videoTile.includes("<GalleryPinBadge"));
  assert.ok(videoTile.includes("<GalleryItemMenu"));
  assert.ok(videoTile.includes("<GalleryItemMetadata"));
  assert.ok(
    videoTile.indexOf("<GalleryItemMetadata") > videoTile.indexOf("</Tooltip>"),
  );
  assert.ok(videoPage.includes("state.showGalleryMetadata"));
  assert.match(
    videoPage,
    /ref=\{stripRef\}[\s\S]*?items-start[\s\S]*?overflow-y-hidden/,
  );

  // Audio: TtsOutput & SeparateOutput gate metadata on showGalleryMetadata and preserve row controls
  assert.ok(ttsWorkspace.includes("state.showGalleryMetadata"));
  assert.match(
    ttsWorkspace,
    /function HistoryRowMeta\([\s\S]*?clip:\s*AudioGalleryClip/,
  );
  assert.ok(ttsWorkspace.includes("model={clip.model}"));
  assert.ok(ttsWorkspace.includes("createdAt={clip.created_at}"));
  assert.ok(ttsWorkspace.includes("togglePreview: rowPreview.toggle"));
  assert.ok(ttsWorkspace.includes("actions.togglePreview(clip.id)"));
  assert.ok(separatePage.includes("state.showGalleryMetadata"));
  assert.ok(separatePage.includes("suffix={separationGroupSummary(group)}"));

  // Protected exclusions remain untouched
  for (const excluded of [
    "features/audio/components/stem-mixer.tsx",
    "features/audio/transcript-gallery.tsx",
    "features/library/components/library-cards.tsx",
  ]) {
    const content = readSrc(excluded);
    assert.ok(
      !content.includes("showGalleryMetadata"),
      `${excluded} must stay untouched`,
    );
    assert.ok(
      !content.includes("GalleryItemMetadata"),
      `${excluded} must stay untouched`,
    );
  }

  // Settings UI, search index, and i18n keys
  assert.ok(libraryTab.includes('toggle("showGalleryMetadata"'));
  assert.ok(settingsSearch.includes('"settings.library.showGalleryMetadata"'));
  assert.ok(en.includes("showGalleryMetadata:"));
  assert.ok(en.includes("showGalleryMetadataDescription:"));
});

test("day rollover store shares one visibility-aware interval and refreshes GalleryItemMetadata across midnight and timezone changes", () => {
  assert.equal(libraryCurrentDay, currentDay);

  const realNow = Date.now;
  const originalWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
  const originalDocument = Object.getOwnPropertyDescriptor(
    globalThis,
    "document",
  );

  let now = Date.parse("2026-12-09T15:59:00Z"); // 2026-12-09 23:59 in Asia/Kuala_Lumpur
  let nextTimerId = 1;
  let createdIntervals = 0;
  const activeIntervals = new Map<number, { fn: () => void; ms: number }>();
  const visibilityListeners = new Set<() => void>();
  const fakeDocument = {
    hidden: false,
    addEventListener(type: string, listener: () => void) {
      if (type === "visibilitychange") {
        visibilityListeners.add(listener);
      }
    },
    removeEventListener(type: string, listener: () => void) {
      if (type === "visibilitychange") {
        visibilityListeners.delete(listener);
      }
    },
  };
  const fakeWindow = {
    setInterval(fn: () => void, ms: number) {
      const id = nextTimerId++;
      createdIntervals += 1;
      activeIntervals.set(id, { fn, ms });
      return id;
    },
    clearInterval(id: number | undefined) {
      if (id !== undefined) {
        activeIntervals.delete(id);
      }
    },
  };

  Date.now = () => now;
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: fakeWindow,
  });
  Object.defineProperty(globalThis, "document", {
    configurable: true,
    value: fakeDocument,
  });

  const unsubscribes: Array<() => void> = [];
  let notifications = 0;

  try {
    setTimeFormat("24h");
    setTimeZone("Asia/Kuala_Lumpur");

    const timeFormatModule = loadWithStubs<
      typeof import("../src/lib/time-format.ts")
    >(
      new URL("../src/lib/time-format.ts", import.meta.url),
      {
        react: {
          useSyncExternalStore: (
            subscribe: (onStoreChange: () => void) => () => void,
            getSnapshot: () => unknown,
          ) => {
            unsubscribes.push(
              subscribe(() => {
                notifications += 1;
              }),
            );
            return getSnapshot();
          },
        },
      },
      { relativePassthrough: true },
    );

    const { GalleryItemMetadata } = loadWithStubs<{
      GalleryItemMetadata: (
        props: Record<string, unknown>,
      ) => StubElement | null;
    }>(
      new URL("../src/components/gallery-item-metadata.tsx", import.meta.url),
      {
        "react/jsx-runtime": stubJsxRuntime(),
        "@/i18n": { useLocale: () => "en" },
        "@/lib/gallery-metadata": { buildGalleryMetadataDisplay },
        "@/lib/time-format": {
          useTimeFormat: () => "24h",
          useCurrentDay: timeFormatModule.useCurrentDay,
        },
        "@/lib/utils": {
          cn: (...parts: unknown[]) => parts.filter(Boolean).join(" "),
        },
      },
    );

    // Hidden and undated metadata pass enabled=false and never start a timer.
    assert.equal(
      GalleryItemMetadata({
        model: "unsloth/FLUX.2-klein-4B-GGUF",
        createdAt: "2026-12-09T15:00:00Z",
        visible: false,
      }),
      null,
    );
    assert.ok(
      GalleryItemMetadata({
        model: "unsloth/FLUX.2-klein-4B-GGUF",
        createdAt: null,
        visible: true,
      }),
    );
    assert.equal(activeIntervals.size, 0);
    assert.equal(visibilityListeners.size, 0);
    unsubscribes.splice(0).forEach((unsub) => unsub());

    // Two visible dated tiles share a single 30s interval and render bare time before KL midnight.
    const tileProps = {
      model: "unsloth/FLUX.2-klein-4B-GGUF",
      createdAt: "2026-12-09T15:00:00Z", // 23:00 in Asia/Kuala_Lumpur
      visible: true,
    };
    const tileA = GalleryItemMetadata(tileProps);
    const tileB = GalleryItemMetadata(tileProps);
    assert.equal(textContent(tileA), "FLUX.2-klein-4B23:00");
    assert.equal(textContent(tileB), "FLUX.2-klein-4B23:00");
    assert.equal(activeIntervals.size, 1);
    assert.equal(createdIntervals, 1);
    assert.equal([...activeIntervals.values()][0]?.ms, 30_000);
    assert.equal(visibilityListeners.size, 1);

    // Same-day tick produces no notifications.
    now = Date.parse("2026-12-09T15:59:30Z");
    [...activeIntervals.values()][0]?.fn();
    assert.equal(notifications, 0);

    // Crossing midnight in Asia/Kuala_Lumpur (still Dec 9 in UTC) notifies subscribers and renders "Yesterday".
    now = Date.parse("2026-12-09T16:00:30Z"); // 2026-12-10 00:00:30 KL
    [...activeIntervals.values()][0]?.fn();
    assert.equal(notifications, 2);

    const rerendered = GalleryItemMetadata(tileProps);
    assert.equal(textContent(rerendered), "FLUX.2-klein-4BYesterday");
    // Drop the extra subscription created by the manual re-render call so two tiles remain mounted.
    unsubscribes.pop()?.();
    assert.equal(activeIntervals.size, 1);

    // Hiding the tab pauses the interval; returning after midnight notifies immediately.
    fakeDocument.hidden = true;
    for (const listener of visibilityListeners) {
      listener();
    }
    assert.equal(activeIntervals.size, 0);

    now = Date.parse("2026-12-10T16:00:30Z"); // 2026-12-11 00:00:30 KL
    fakeDocument.hidden = false;
    for (const listener of visibilityListeners) {
      listener();
    }
    assert.equal(activeIntervals.size, 1);
    assert.equal(notifications, 4);

    // Changing the configured timezone across a day boundary notifies immediately via notify() (no interval tick).
    timeFormatModule.setTimeZone("UTC"); // 2026-12-10 in UTC vs 2026-12-11 in KL
    assert.equal(notifications, 6);

    // Unsubscribing all listeners cleans up both the interval and visibilitychange listener.
    unsubscribes.pop()?.();
    assert.equal(activeIntervals.size, 1);
    assert.equal(visibilityListeners.size, 1);
    unsubscribes.pop()?.();
    assert.equal(activeIntervals.size, 0);
    assert.equal(visibilityListeners.size, 0);
  } finally {
    for (const unsub of unsubscribes) {
      unsub();
    }
    Date.now = realNow;
    if (originalWindow) {
      Object.defineProperty(globalThis, "window", originalWindow);
    } else {
      Reflect.deleteProperty(globalThis, "window");
    }
    if (originalDocument) {
      Object.defineProperty(globalThis, "document", originalDocument);
    } else {
      Reflect.deleteProperty(globalThis, "document");
    }
  }
});
