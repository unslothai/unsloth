// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { register } from "node:module";

import type * as CreateStore from "../../src/features/create/create-store.ts";
import { jsxRuntime, react, zustandCreate } from "./component-view.ts";
import { loadWithStubs } from "./module-stubs.ts";

const PAGE = {
  "@/components/media-size-controls": {
    ASPECT_RATIOS: { "4:3": [4, 3], "3:2": [3, 2], "16:9": [16, 9] },
  },
  "@/components/ui/sidebar": {
    useSidebar: () => ({ isMobile: false, pinned: true }),
  },
  "@/features/library/favorites-store": {
    useLibraryFavoritesStore: (select: (state: object) => unknown) =>
      select({ ids: new Set() }),
  },
  "@/features/library/store": {
    useLibraryStore: (select: (state: object) => unknown) =>
      select({ items: [] }),
  },
  "@/hooks/use-media-rail-width": {
    MEDIA_RAIL_ROOT_ATTR: "data-media-rail-root",
    MEDIA_RAIL_WIDTH_MIN: 264,
    useMediaRailWidth: () => ({ max: 760, width: 336, scale: 1 }),
  },
  "@/hooks/use-scroll-fades": { useScrollFades: () => ({}) },
  "@/hooks/use-edge-fades": { useEdgeFades: () => undefined },
  "@/hooks/use-composer-text-fade": { useComposerTextFade: () => undefined },
  "@/hooks/use-ui-space-scale": { useUiSpaceScale: () => 1 },
  "@/hooks/use-full-install-upgrade": {
    useFullInstallUpgrade: () => null,
    useFullInstallBringsVideo: () => null,
    usePyTorchCanBeAdded: () => false,
  },
  "@/config/env": { usePlatformStore: (select: (state: object) => unknown) => select({ lightInstall: false }) },
  "@/lib/toast-offset": { watchComposerClearance: () => undefined },
  "./example-marks": {
    useLoadedExampleMarks: () => ({ marks: { cat: "starred" } }),
  },
};

register("../bundler-resolver.mjs", import.meta.url);
const plain = {
  "@/lib/media-metadata": await import("../../src/lib/media-metadata.ts"),
  "@/lib/strip-selection": await import("../../src/lib/strip-selection.ts"),
  "./wall-items": await import("../../src/features/create/wall-items.ts"),
  "./wall-layout": await import("../../src/features/create/wall-layout.ts"),
  "./wall-sort": await import("../../src/features/create/wall-sort.ts"),
};

const source = (path: string) =>
  new URL(`../../src/features/create/${path}`, import.meta.url);

const parts = new Proxy({}, { get: (_, name) => name, has: () => true });

Object.assign(globalThis, { matchMedia: () => ({ matches: false }) });

export function createShell(more: Record<string, unknown> = {}) {
  const store = loadWithStubs<typeof CreateStore>(source("create-store.ts"), {
    react,
    zustand: {
      create: () => (init: Parameters<typeof zustandCreate>[0]) => {
        const made = zustandCreate(init);
        return Object.assign(
          (select = (state: unknown) => state) => made(select),
          made,
        );
      },
    },
    "zustand/middleware": { persist: (init: unknown) => init },
    ...plain,
  });
  const known: Record<string, unknown> = {
    react: {
      ...react,
      memo: (component: unknown) => component,
      lazy: () => "Lazy",
      createContext: () => ({}),
    },
    "react/jsx-runtime": jsxRuntime,
    "@/lib/utils": {
      cn: (...names: unknown[]) => names.filter(Boolean).join(" "),
    },
    "@/i18n": {
      useT: () => (key: string) => key,
      useLocale: () => "en",
      translate: (key: string) => key,
    },
    "@tanstack/react-router": {
      useNavigate: () => () => Promise.resolve(),
      useRouterState: ({ select }: { select: (state: object) => unknown }) =>
        select({ location: { pathname: "/images" } }),
    },
    "./create-store": store,
    ...plain,
    ...PAGE,
    ...more,
  };
  const load = <T>(path: string): T =>
    loadWithStubs<T>(
      source(path),
      new Proxy(known, {
        has: () => true,
        get: (_, name) => known[name as string] ?? parts,
      }),
    );
  return { store, view: store.useCreateView, load, stubs: known };
}
