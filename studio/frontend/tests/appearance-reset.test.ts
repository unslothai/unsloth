// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./helpers/tauri-webview-resolver.mjs", import.meta.url);
register("./helpers/settings-api-resolver.mjs", import.meta.url);
const { store } = installLocalStorageFake();
const attrs = new Map<string, string>();
Object.assign(globalThis.document, {
  documentElement: {
    style: {},
    classList: { contains: () => false },
    getAttribute: (name: string) => attrs.get(name) ?? null,
    setAttribute: (name: string, value: string) => attrs.set(name, value),
    removeAttribute: (name: string) => attrs.delete(name),
  },
});

const { useMaterialStore } = await import(
  "../src/features/chat-background/material.ts"
);
const customStore = await import(
  "../src/features/settings/stores/appearance-custom-store.ts"
);
const themeStore = await import("../src/features/settings/stores/theme-store.ts");
const colorThemes = await import("../src/features/settings/lib/color-themes.ts");
const pending = await import(
  "../src/features/settings/lib/client-prefs-pending.ts"
);
const { DEFAULT_CUSTOMIZATION, useAppearanceCustomStore } = customStore;
const { getPalette, setPalette } = themeStore;

const SNAPSHOT = "../src/features/settings/appearance-theme/snapshot.ts";
type Background = { visibility: number; blob: Blob } | null;
let background: Background = null;
let imageStores = true;
const backgroundWrites: Background[] = [];
let holiday: Record<string, unknown> = {};
const { isDefaultLook, rememberLook, resetLook } = loadWithStubs<
  typeof import("../src/features/settings/appearance-theme/snapshot.ts")
>(new URL(SNAPSHOT, import.meta.url), {
  "@/features/chat-background": {
    useMaterialStore,
    hydrateBackground: () => Promise.resolve(),
    useBackgroundStore: { getState: () => ({ value: background }) },
    sanitizeAdjustments: ({ visibility }: { visibility: number }) => ({
      visibility,
    }),
    beginBackgroundUpload: () => 1,
    finishBackgroundUpload: async (_ticket: number, value: Background) => {
      backgroundWrites.push(value);
      return imageStores;
    },
  },
  "@/lib/base64-bytes": {},
  "@/lib/image-fit": {},
  "@/lib/native-files": {},
  "../../holiday/holiday-store.ts": {
    // As the real one: a pick records where to return to and ends a removal.
    pickHolidayTheme: (id: string) => {
      holiday = { restorePalette: getPalette(), removedSeason: null };
      setPalette(id as Parameters<typeof setPalette>[0]);
    },
    useHolidayStore: {
      getState: () => holiday,
      setState: (next: Record<string, unknown>) => {
        holiday = { ...holiday, ...next };
      },
    },
  },
  "../lib/color-themes.ts": colorThemes,
  "../lib/client-prefs-pending.ts": pending,
  "../stores/appearance-custom-store.ts": customStore,
  "../stores/theme-store.ts": themeStore,
  "./theme-file.ts": {},
});

const GLASS_FIELDS = ["material", "style", "strength", "lens", "menus", "scope"] as const;
const glassNow = () => {
  const state = useMaterialStore.getState();
  return Object.fromEntries(GLASS_FIELDS.map((key) => [key, state[key]]));
};
const DEFAULT_GLASS = {
  material: "solid",
  style: "liquid-3d",
  strength: { light: 40, dark: 15 },
  lens: "off",
  menus: true,
  scope: "all",
};
const OTHER_GLASS = {
  style: "liquid",
  strength: { light: 70, dark: 80 },
  lens: "magnify",
  menus: false,
  scope: "chats",
} as const;

const lookIsDefault = () =>
  isDefaultLook({
    palette: getPalette(),
    customization: useAppearanceCustomStore.getState().customization,
    glass: useMaterialStore.getState(),
  });

function freshLook() {
  setPalette("standard");
  useAppearanceCustomStore.setState({ customization: DEFAULT_CUSTOMIZATION });
  useMaterialStore.setState(useMaterialStore.getInitialState());
  store.clear();
}

test("a color theme, Glass or a customization alone makes the look non-default", () => {
  freshLook();
  assert.equal(lookIsDefault(), true);

  setPalette("matcha");
  assert.equal(lookIsDefault(), false);

  freshLook();
  useMaterialStore.getState().setEnabled(true);
  assert.equal(lookIsDefault(), false);

  freshLook();
  useAppearanceCustomStore.getState().patch({ contrast: 60 });
  assert.equal(lookIsDefault(), false);
});

test("options remembered by switched-off Glass do not count, since the page hides them", () => {
  freshLook();
  useMaterialStore.setState(OTHER_GLASS);
  assert.equal(lookIsDefault(), true);
});

test("a reset restores the color theme, Glass and customization, in storage too", () => {
  freshLook();
  setPalette("matcha");
  useMaterialStore.setState({ ...OTHER_GLASS, material: "liquid" });
  useAppearanceCustomStore.getState().patch({ contrast: 60 });

  resetLook();

  assert.equal(getPalette(), "standard");
  assert.equal(store.get("palette"), "standard");
  assert.equal(attrs.has("data-palette"), false);
  assert.deepEqual(glassNow(), DEFAULT_GLASS);
  assert.deepEqual(
    JSON.parse(store.get("unsloth_window_material") ?? "null").state,
    DEFAULT_GLASS,
  );
  assert.deepEqual(
    useAppearanceCustomStore.getState().customization,
    DEFAULT_CUSTOMIZATION,
  );
  assert.equal(lookIsDefault(), true);
});

test("a reset from a holiday theme returns to the standard one", () => {
  freshLook();
  setPalette("evergreen");
  resetLook();
  assert.equal(getPalette(), "standard");
});

test("a reset reaches the account even where this window already has the defaults", () => {
  freshLook();
  const before = useAppearanceCustomStore.getState().replacedRevision;
  const forced: unknown[] = [];
  const stop = useMaterialStore.subscribe(() =>
    forced.push(pending.forcedFields("material")),
  );
  resetLook();
  stop();
  assert.equal(
    useAppearanceCustomStore.getState().replacedRevision,
    before + 1,
  );
  assert.equal(forced.length, 1);
  assert.deepEqual(new Set(forced[0] as string[]), new Set(GLASS_FIELDS));
});

test("undo puts back the look, the holiday state and the background image", async () => {
  freshLook();
  holiday = { restorePalette: "matcha", removedSeason: null };
  setPalette("evergreen");
  useMaterialStore.setState({ ...OTHER_GLASS, material: "liquid" });
  useAppearanceCustomStore
    .getState()
    .patch({ contrast: 60, reduceMotion: "off" });
  background = { visibility: 70, blob: new Blob(["image"]) };
  backgroundWrites.length = 0;
  const image = background;

  const { before, restore } = await rememberLook();
  resetLook();
  background = null;
  assert.equal(lookIsDefault(), true);

  assert.equal(await restore(before, true), true);
  assert.equal(getPalette(), "evergreen");
  assert.deepEqual(holiday, { restorePalette: "matcha", removedSeason: null });
  assert.deepEqual(glassNow(), { ...OTHER_GLASS, material: "liquid" });
  const { contrast, reduceMotion } =
    useAppearanceCustomStore.getState().customization;
  assert.deepEqual([contrast, reduceMotion], [60, "off"]);
  assert.equal(backgroundWrites.length, 1);
  assert.equal(backgroundWrites[0]?.visibility, 70);
  // By identity: deepEqual treats two blobs of one size as equal.
  assert.equal(backgroundWrites[0]?.blob, image.blob);
});

test("undo reports a background image it could not store, and can leave the image alone", async () => {
  freshLook();
  background = { visibility: 70, blob: new Blob(["image"]) };
  imageStores = false;
  const { before, restore } = await rememberLook();
  assert.equal(await restore(before, true), false);
  backgroundWrites.length = 0;
  assert.equal(await restore(before, false), true);
  assert.equal(backgroundWrites.length, 0);
  imageStores = true;
  background = null;
});

test("the button checks the whole look, and its toast offers an Undo that restores it", () => {
  const controls = readSrc(
    "features/settings/components/appearance-custom-controls.tsx",
  );
  const reset = controls.slice(
    controls.indexOf("export function ResetCustomizationButton"),
  );
  assert.match(
    reset,
    /isDefaultLook\(\{ palette, customization, glass: \{ material \} \}\) &&/,
  );
  assert.match(
    reset,
    /void restore\(before, before\.background !== null && !imageKept\)/,
  );
  assert.match(
    reset,
    /toast\.success\(t\("settings\.appearance\.custom\.resetDone"\), \{ action \}\)/,
  );
});
